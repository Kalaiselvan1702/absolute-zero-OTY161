import { AlertTriangle, X } from 'lucide-react';
import { CommandProvider, useCommand } from './state/CommandContext';
import { TopBar } from './components/layout/TopBar';
import { SidebarNav } from './components/layout/SidebarNav';
import { PlaybackBar } from './components/layout/PlaybackBar';
import { WeatherUpdateModal } from './components/layout/WeatherUpdateModal';
import {
  BackendDisconnectedBanner,
  BackendDisconnectedPanel,
  FirelineLoader,
} from './components/shared/FirelineLoader';
import { firelineApiClient } from './api/client';
import { CommandOverviewView } from './views/CommandOverviewView';
import { ContainmentView } from './views/ContainmentView';
import { AnalyticsView } from './views/AnalyticsView';
import { ProvenanceView } from './views/ProvenanceView';
import { BlackoutView } from './views/BlackoutView';

function FirelineShell() {
  const {
    loading,
    loadingStage,
    error,
    clearError,
    backendConnected,
    backendDisconnectedError,
    retryingConnection,
    retryBackendConnection,
    scenarioLoading,
    activeView,
    manifest,
  } = useCommand();

  if (loading) {
    return (
      <FirelineLoader
        mode={loadingStage}
        fullScreen
        title={
          loadingStage === 'boot'
            ? 'Connecting to FIRELINE backend'
            : loadingStage === 'scenario'
              ? 'Loading curated scenarios & terrain'
              : 'Preparing initial simulation'
        }
      />
    );
  }

  if (!manifest || (!backendConnected && backendDisconnectedError)) {
    return (
      <BackendDisconnectedPanel
        fullScreen
        message={
          backendDisconnectedError ??
          error ??
          'Unable to connect to the authoritative FIRELINE Python backend.'
        }
        apiOrigin={firelineApiClient.apiDisplayOrigin}
        onRetry={retryBackendConnection}
        retrying={retryingConnection}
      />
    );
  }

  return (
    <div className="flex h-dvh w-screen flex-col overflow-hidden bg-void text-text-primary">
      <a
        href="#main-workspace"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-md focus:border focus:border-accent focus:bg-surface focus:px-3 focus:py-2 focus:text-[13px] focus:text-text-primary"
      >
        Skip to main workspace
      </a>

      <TopBar />

      {!backendConnected && backendDisconnectedError && (
        <BackendDisconnectedBanner
          message={backendDisconnectedError}
          onRetry={retryBackendConnection}
        />
      )}

      {backendConnected && error && (
        <div
          role="alert"
          className="z-30 flex flex-wrap items-center justify-between gap-2 border-b border-[#8C6423] bg-[#2C2111] px-4 py-2 text-[12px] text-[#F7DFB2]"
        >
          <div className="flex min-w-0 items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-[#F0B44C]" aria-hidden="true" />
            <span className="shrink-0 font-mono text-[11px] font-semibold uppercase">Request Error</span>
            <span className="min-w-0 break-words text-text-secondary">{error}</span>
          </div>
          <button
            type="button"
            onClick={clearError}
            aria-label="Dismiss error banner"
            className="inline-flex cursor-pointer items-center gap-1 rounded border border-[#9E732E] bg-[#3E2E17] px-2.5 py-1 font-mono text-[11px] font-medium text-[#FCE9C5] hover:bg-[#4F3B1D]"
          >
            <X className="h-3 w-3" aria-hidden="true" />
            Dismiss
          </button>
        </div>
      )}

      <div className="relative flex min-h-0 flex-1 flex-col-reverse md:flex-row">
        <SidebarNav />
        <main id="main-workspace" className="relative flex min-h-0 min-w-0 flex-1 flex-col">
          {scenarioLoading && (
            <div className="pointer-events-none absolute inset-0 z-30 flex items-center justify-center bg-[#0B1117]/75 backdrop-blur-[2px]">
              <FirelineLoader mode="scenario" compact />
            </div>
          )}
          {activeView === 'twin' && <CommandOverviewView />}
          {activeView === 'containment' && <ContainmentView />}
          {activeView === 'analytics' && <AnalyticsView />}
          {activeView === 'provenance' && <ProvenanceView />}
          {activeView === 'blackout' && <BlackoutView />}
        </main>
      </div>

      <PlaybackBar />
      <WeatherUpdateModal />
    </div>
  );
}

export default function App() {
  return (
    <CommandProvider>
      <FirelineShell />
    </CommandProvider>
  );
}
