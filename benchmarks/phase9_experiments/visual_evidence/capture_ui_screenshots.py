"""Playwright screenshot capture for FIRELINE Phase 9 visual QA (before/after)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright


def wait_for_http(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if 200 <= resp.status < 400:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.4)
    raise RuntimeError(f"Timed out waiting for {url}: {last_err}")


def save_both(page: Page, repo_dir: Path, brain_dir: Path, filename: str, *, full_page: bool = False) -> tuple[Path, Path]:
    import base64
    repo_path = repo_dir / filename
    brain_path = brain_dir / filename
    print(f"[capture] saving {filename} ...", flush=True)
    try:
        page.screenshot(path=str(repo_path), full_page=full_page, animations="disabled", timeout=15000)
    except Exception as exc:
        print(f"[capture] screenshot fallback via CDP for {filename}: {exc}", flush=True)
        cdp = page.context.new_cdp_session(page)
        res = cdp.send("Page.captureScreenshot", {"format": "png"})
        repo_path.write_bytes(base64.b64decode(res["data"]))
        cdp.detach()
    shutil.copy2(repo_path, brain_path)
    print(f"[capture] saved {filename}", flush=True)
    return repo_path, brain_path


def wait_for_dashboard_ready(page: Page) -> None:
    # Wait until the main workspace or nav appears and loader disappears
    page.wait_for_selector("nav[aria-label='Primary workspace navigation']", timeout=45000)
    page.wait_for_timeout(1200)
    # Wait for scenario loading overlay to vanish if present
    loader = page.locator("text=Preparing initial simulation")
    if loader.count() > 0:
        loader.wait_for(state="detached", timeout=30000)
    page.wait_for_timeout(800)


def click_nav(page: Page, short_label: str) -> None:
    nav = page.locator("nav[aria-label='Primary workspace navigation']")
    btn = nav.locator("button", has_text=short_label).first
    btn.click(force=True)
    page.wait_for_timeout(900)


def capture_all(base_url: str, api_url: str, phase: str, repo_out: Path, brain_out: Path) -> list[dict[str, Any]]:
    wait_for_http(f"{api_url}/api/health", timeout_s=30)
    wait_for_http(base_url, timeout_s=30)

    with urllib.request.urlopen(f"{api_url}/api/health", timeout=5) as resp:
        health = json.loads(resp.read().decode("utf-8"))
    print("API /api/health:", json.dumps(health, indent=2))

    repo_out.mkdir(parents=True, exist_ok=True)
    brain_out.mkdir(parents=True, exist_ok=True)

    prefix = f"{phase}_"
    results: list[dict[str, Any]] = []
    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(
                channel="msedge",
                headless=True,
                args=["--enable-webgl"],
            )
        except Exception:
            browser = pw.chromium.launch(
                headless=True,
                args=["--enable-webgl", "--use-gl=angle", "--use-angle=swiftshader"],
            )
        try:
            # 1. Desktop 1440x900
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page = ctx.new_page()
            page.on("console", lambda m: console_errors.append(f"[{m.type}] {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(base_url, wait_until="domcontentloaded")
            wait_for_dashboard_ready(page)

            # Overview (initial live load)
            r, b = save_both(page, repo_out, brain_out, f"{prefix}overview.png")
            results.append({"name": f"{prefix}overview.png", "repo": str(r), "brain": str(b), "desc": "Command Twin overview on initial live backend load"})

            # Run Full simulation so Twin 2D, Containment, and Analytics show real engine results
            run_full_btn = page.locator("button:has-text('Run Full')").first
            if run_full_btn.count() > 0 and run_full_btn.is_enabled():
                run_full_btn.click()
                # Wait up to 90s for Run Full to finish (Run Full button disappears once session is COMPLETED)
                run_full_btn.wait_for(state="detached", timeout=90000)
                page.wait_for_timeout(1000)

            step_text_after_run = page.locator("footer[aria-label='Simulation timeline and playback controls']").inner_text()

            r, b = save_both(page, repo_out, brain_out, f"{prefix}twin_2d.png")
            results.append({"name": f"{prefix}twin_2d.png", "repo": str(r), "brain": str(b), "desc": "Twin 2D tactical grid after live full simulation"})

            # Interactive Weather Modal test & capture (Stage E2 / after)
            weather_modal_verified = False
            if phase == "after":
                # Extend +24 first if available so there is a weather gap/forecast window, then open Weather modal
                ext_btn = page.locator("footer button:has-text('+24')").first
                if ext_btn.count() > 0 and ext_btn.is_enabled():
                    ext_btn.click(force=True)
                    page.wait_for_timeout(1500)
                wx_btn = page.locator("footer button:has-text('Weather'), footer button:has-text('Wx Paused')").first
                if wx_btn.count() > 0:
                    wx_btn.wait_for(state="visible", timeout=15000)
                    page.wait_for_function(
                        """() => {
                            const b = Array.from(document.querySelectorAll('footer button')).find(el => /Weather|Wx Paused/.test(el.textContent || ''));
                            return Boolean(b && !b.disabled);
                        }""",
                        timeout=15000,
                    )
                    wx_btn.click(force=True)
                    page.wait_for_selector("div[role='dialog']", timeout=8000)
                    page.wait_for_timeout(600)
                    r, b = save_both(page, repo_out, brain_out, f"{prefix}weather_modal.png")
                    results.append({"name": f"{prefix}weather_modal.png", "repo": str(r), "brain": str(b), "desc": "Interactive WeatherUpdateModal dialog with forecast inputs"})
                    apply_btn = page.locator("div[role='dialog'] button:has-text('Apply Weather')").first
                    weather_modal_note = "not_clicked"
                    if apply_btn.count() > 0 and apply_btn.is_enabled():
                        print("[capture] clicking Apply Weather", flush=True)
                        apply_btn.click(force=True)
                        page.wait_for_function(
                            """() => {
                                const dlg = document.querySelector("div[role='dialog']");
                                if (!dlg) return true;
                                const txt = dlg.textContent || '';
                                return txt.includes('Weather timeline updated') || txt.includes('READY') || dlg.querySelector('[role="alert"]') !== null;
                            }""",
                            timeout=15000,
                        )
                        weather_modal_note = page.locator("div[role='dialog']").inner_text().replace("\n", " | ")[:400] if page.locator("div[role='dialog']").count() > 0 else "closed_cleanly"
                        weather_modal_verified = "READY" in weather_modal_note or "updated" in weather_modal_note or weather_modal_note == "closed_cleanly"
                        close_btn = page.locator("div[role='dialog'] button:has-text('Close')").first
                        if close_btn.count() > 0:
                            close_btn.click(force=True)
                            page.wait_for_timeout(400)

            # Twin 3D
            btn_3d = page.locator("div[aria-label='Map view dimension'] button", has_text="3D").first
            if btn_3d.count() > 0:
                btn_3d.click(force=True)
                page.wait_for_timeout(2000)
            r, b = save_both(page, repo_out, brain_out, f"{prefix}twin_3d.png")
            results.append({"name": f"{prefix}twin_3d.png", "repo": str(r), "brain": str(b), "desc": "Twin 3D heightfield canvas on live dataset"})

            # Switch back to 2D so nav transitions are clean
            btn_2d = page.locator("div[aria-label='Map view dimension'] button", has_text="2D").first
            if btn_2d.count() > 0:
                btn_2d.click(force=True)
                page.wait_for_timeout(500)

            # Plan / Containment
            click_nav(page, "Plan")
            page.wait_for_timeout(800)
            r, b = save_both(page, repo_out, brain_out, f"{prefix}containment.png")
            results.append({"name": f"{prefix}containment.png", "repo": str(r), "brain": str(b), "desc": "Plan/Containment candidates and baseline comparison"})

            # Analytics
            click_nav(page, "Charts")
            page.wait_for_timeout(900)
            r, b = save_both(page, repo_out, brain_out, f"{prefix}analytics.png")
            results.append({"name": f"{prefix}analytics.png", "repo": str(r), "brain": str(b), "desc": "Analytics progression charts and forcing curves"})

            # Intel / BLACKOUT (wait for causal replay loader to finish)
            click_nav(page, "Intel")
            loader_bo = page.locator("text=Replaying causal sensor streams")
            if loader_bo.count() > 0:
                loader_bo.wait_for(state="detached", timeout=60000)
            page.wait_for_timeout(1200)
            r, b = save_both(page, repo_out, brain_out, f"{prefix}blackout_intel.png")
            results.append({"name": f"{prefix}blackout_intel.png", "repo": str(r), "brain": str(b), "desc": "BLACKOUT causal sensor replay and forecasts"})

            # Data / Provenance
            click_nav(page, "Data")
            page.wait_for_timeout(700)
            r, b = save_both(page, repo_out, brain_out, f"{prefix}provenance_data.png")
            results.append({"name": f"{prefix}provenance_data.png", "repo": str(r), "brain": str(b), "desc": "Data provenance, quality warnings, and audit status"})

            ctx.close()

            responsive_checks: dict[str, Any] = {}

            # 2. Tablet 768x1024
            t_ctx = browser.new_context(viewport={"width": 768, "height": 1024}, device_scale_factor=1)
            t_page = t_ctx.new_page()
            t_page.goto(base_url, wait_until="domcontentloaded")
            wait_for_dashboard_ready(t_page)
            responsive_checks["768px"] = t_page.evaluate(
                "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
            )
            r, b = save_both(t_page, repo_out, brain_out, f"{prefix}tablet_768.png")
            results.append({"name": f"{prefix}tablet_768.png", "repo": str(r), "brain": str(b), "desc": "Tablet 768x1024 responsive Twin overview"})
            t_ctx.close()

            # 3. Mobile 390x844
            m_ctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=1)
            m_page = m_ctx.new_page()
            m_page.goto(base_url, wait_until="domcontentloaded")
            wait_for_dashboard_ready(m_page)
            responsive_checks["390px"] = m_page.evaluate(
                "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
            )
            r, b = save_both(m_page, repo_out, brain_out, f"{prefix}mobile_390.png")
            results.append({"name": f"{prefix}mobile_390.png", "repo": str(r), "brain": str(b), "desc": "Mobile 390x844 responsive Twin overview"})
            m_ctx.close()

            # 4. Mobile 375x812 (Stage E2 check)
            if phase == "after":
                m375_ctx = browser.new_context(viewport={"width": 375, "height": 812}, device_scale_factor=1)
                m375_page = m375_ctx.new_page()
                m375_page.goto(base_url, wait_until="domcontentloaded")
                wait_for_dashboard_ready(m375_page)
                responsive_checks["375px"] = m375_page.evaluate(
                    "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
                )
                r, b = save_both(m375_page, repo_out, brain_out, f"{prefix}mobile_375.png")
                results.append({"name": f"{prefix}mobile_375.png", "repo": str(r), "brain": str(b), "desc": "Mobile 375x812 responsive Twin overview"})
                m375_ctx.close()
        finally:
            browser.close()

    summary = {
        "phase": phase,
        "base_url": base_url,
        "api_url": api_url,
        "health_status": health.get("status"),
        "step_text_after_run_full": step_text_after_run.replace("\n", " "),
        "weather_modal_verified": weather_modal_verified,
        "weather_modal_note": locals().get("weather_modal_note"),
        "responsive_checks": responsive_checks,
        "screenshots": results,
        "console_errors": console_errors,
        "page_errors": page_errors,
    }
    (repo_out / f"{phase}_capture_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:5173")
    parser.add_argument("--api-url", default="http://127.0.0.1:8787")
    parser.add_argument("--phase", choices=("before", "after"), default="before")
    parser.add_argument("--repo-out", required=True)
    parser.add_argument("--brain-out", required=True)
    args = parser.parse_args()
    capture_all(
        args.base_url,
        args.api_url,
        args.phase,
        Path(args.repo_out),
        Path(args.brain_out),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
