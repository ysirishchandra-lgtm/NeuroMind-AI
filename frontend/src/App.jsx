import { useCallback, useEffect, useState } from 'react';
import './App.css';
import { SidebarNav } from './components/layout/SidebarNav';
import { TopBar } from './components/layout/TopBar';
import { DisclaimerBanner } from './components/layout/DisclaimerBanner';
import { ExecutiveOverview } from './components/panels/ExecutiveOverview';
import { DatasetPanel } from './components/DatasetPanel';
import { PreprocessingPanel } from './components/PreprocessingPanel';
import { ModelLabPanel } from './components/panels/ModelLabPanel';
import { ModelWorkspacePanel } from './components/ModelWorkspacePanel';
import { ComparisonPanel } from './components/ComparisonPanel';
import { PredictionWorkspacePanel } from './components/panels/PredictionWorkspacePanel';
import { CustomUploadPanel } from './components/panels/CustomUploadPanel';
import {
  compareModels,
  evaluateModelA,
  evaluateModelB,
  fetchHealth,
  fetchPipelineStatus,
  fetchPreprocessingConfig,
  inspectDataset,
  predictModelA,
  predictModelB,
  runPreprocessing,
  trainModelA,
  trainModelB,
} from './services/api';

const INITIAL_MODEL_STATE = {
  evaluation: null,
  loadingEval: false,
  training: false,
  predicting: false,
  predictionResult: null,
  error: '',
};

function App() {
  const [activeSection, setActiveSection] = useState('overview');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [pipeline, setPipeline] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Dataset inspection state
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [datasetError, setDatasetError] = useState('');
  const [downloadIfMissing, setDownloadIfMissing] = useState(false);

  // Preprocessing state
  const [preprocConfig, setPreprocConfig] = useState(null);
  const [preprocConfigLoading, setPreprocConfigLoading] = useState(false);
  const [preprocResult, setPreprocResult] = useState(null);
  const [preprocRunning, setPreprocRunning] = useState(false);
  const [preprocError, setPreprocError] = useState('');

  // Independent state for Model A and Model B
  const [modelAState, setModelAState] = useState(INITIAL_MODEL_STATE);
  const [modelBState, setModelBState] = useState(INITIAL_MODEL_STATE);

  // Comparison state
  const [comparison, setComparison] = useState(null);
  const [comparisonLoading, setComparisonLoading] = useState(false);
  const [comparisonError, setComparisonError] = useState('');

  const handleLoadEvaluation = useCallback(async (modelKey) => {
    const setState = modelKey === 'model_a' ? setModelAState : setModelBState;
    const evalFn = modelKey === 'model_a' ? evaluateModelA : evaluateModelB;
    setState((prev) => ({ ...prev, loadingEval: true, error: '' }));
    try {
      const data = await evalFn();
      setState((prev) => ({ ...prev, evaluation: data, loadingEval: false }));
      return data;
    } catch (err) {
      setState((prev) => ({
        ...prev,
        loadingEval: false,
        error: err instanceof Error ? err.message : 'Evaluation load failed.',
      }));
      return null;
    }
  }, []);

  const handleCompare = useCallback(async () => {
    setComparisonLoading(true);
    setComparisonError('');
    try {
      const data = await compareModels();
      setComparison(data);
    } catch (err) {
      setComparison(null);
      setComparisonError(
        err instanceof Error ? err.message : 'Unable to compare models.'
      );
    } finally {
      setComparisonLoading(false);
    }
  }, []);

  const loadBackendStatus = useCallback(async () => {
    setLoading(true);
    setError('');
    setPreprocConfigLoading(true);
    try {
      const [healthData, pipelineData] = await Promise.all([
        fetchHealth(),
        fetchPipelineStatus(),
      ]);
      setHealth(healthData);
      setPipeline(pipelineData);

      try {
        const cfgData = await fetchPreprocessingConfig();
        setPreprocConfig(cfgData);
      } catch {
        // Non-fatal if preprocessing config fails during initial poll
      } finally {
        setPreprocConfigLoading(false);
      }

      // Passively load saved evaluations/comparison ONLY if already saved on disk;
      // NEVER trigger model training automatically.
      const available = pipelineData?.models_available || [];
      const tasks = [];
      if (available.includes('model_a')) {
        tasks.push(handleLoadEvaluation('model_a'));
      }
      if (available.includes('model_b')) {
        tasks.push(handleLoadEvaluation('model_b'));
      }
      if (available.includes('model_a') && available.includes('model_b')) {
        tasks.push(handleCompare());
      }
      if (tasks.length > 0) {
        await Promise.all(tasks);
      }
    } catch (err) {
      setHealth(null);
      setPipeline(null);
      setPreprocConfigLoading(false);
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to reach the FastAPI backend.'
      );
    } finally {
      setLoading(false);
    }
  }, [handleCompare, handleLoadEvaluation]);

  useEffect(() => {
    loadBackendStatus();
  }, [loadBackendStatus]);

  const handleInspectDataset = async () => {
    setDatasetLoading(true);
    setDatasetError('');
    try {
      const data = await inspectDataset({
        subject: 1,
        download: downloadIfMissing,
      });
      setDatasetInfo(data);
      const updatedPipeline = await fetchPipelineStatus();
      setPipeline(updatedPipeline);
    } catch (err) {
      setDatasetError(
        err instanceof Error ? err.message : 'Failed to inspect dataset.'
      );
    } finally {
      setDatasetLoading(false);
    }
  };

  const handleRunPreprocessing = async () => {
    setPreprocRunning(true);
    setPreprocError('');
    try {
      const data = await runPreprocessing({
        subject: 1,
        download: downloadIfMissing,
      });
      setPreprocResult(data);
    } catch (err) {
      setPreprocError(
        err instanceof Error ? err.message : 'Preprocessing failed.'
      );
    } finally {
      setPreprocRunning(false);
    }
  };

  const handleTrainModel = async (modelKey) => {
    const setState = modelKey === 'model_a' ? setModelAState : setModelBState;
    const trainFn = modelKey === 'model_a' ? trainModelA : trainModelB;
    setState((prev) => ({
      ...prev,
      training: true,
      error: '',
      predictionResult: null,
    }));
    try {
      const data = await trainFn({ subject: 1, download: downloadIfMissing });
      setState((prev) => ({
        ...prev,
        evaluation: data,
        training: false,
      }));
      const updatedPipeline = await fetchPipelineStatus();
      setPipeline(updatedPipeline);
      const available = updatedPipeline?.models_available || [];
      if (available.includes('model_a') && available.includes('model_b')) {
        await handleCompare();
      }
    } catch (err) {
      setState((prev) => ({
        ...prev,
        training: false,
        error: err instanceof Error ? err.message : 'Training failed.',
      }));
    }
  };

  const handlePredictModel = async (modelKey, payload) => {
    const setState = modelKey === 'model_a' ? setModelAState : setModelBState;
    const predictFn = modelKey === 'model_a' ? predictModelA : predictModelB;
    setState((prev) => ({ ...prev, predicting: true, error: '' }));
    try {
      const data = await predictFn(payload);
      setState((prev) => ({
        ...prev,
        predictionResult: data,
        predicting: false,
      }));
    } catch (err) {
      setState((prev) => ({
        ...prev,
        predicting: false,
        error: err instanceof Error ? err.message : 'Prediction failed.',
      }));
    }
  };

  const backendPillStatus = loading
    ? 'loading'
    : health?.status === 'ok'
      ? 'online'
      : 'offline';

  const backendPillText = loading
    ? 'Connecting...'
    : health?.status === 'ok'
      ? 'Connected'
      : 'Offline';

  return (
    <div className="app-shell">
      <SidebarNav
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        modelsAvailable={pipeline?.models_available ?? []}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      <div className="app-workspace">
        <TopBar
          activeSection={activeSection}
          onSelectSection={setActiveSection}
          backendPillStatus={backendPillStatus}
          backendPillText={backendPillText}
          isLoading={loading}
          onRefresh={loadBackendStatus}
          onOpenMobileNav={() => setMobileNavOpen(true)}
        />

        <main className="main-content">
          {error && (
            <div className="error-banner" role="alert">
              Backend connection error: {error}. Ensure FastAPI is running on port
              8000.
            </div>
          )}

          <div className="section-viewport" key={activeSection}>
            {activeSection === 'overview' && (
              <ExecutiveOverview
                health={health}
                pipeline={pipeline}
                loading={loading}
                datasetInfo={datasetInfo}
                modelAEval={modelAState.evaluation}
                modelBEval={modelBState.evaluation}
                comparison={comparison}
                backendPillStatus={backendPillStatus}
                backendPillText={backendPillText}
                onNavigate={setActiveSection}
              />
            )}

            {activeSection === 'dataset' && (
              <DatasetPanel
                datasetInfo={datasetInfo}
                loading={datasetLoading}
                error={datasetError}
                downloadIfMissing={downloadIfMissing}
                onToggleDownload={setDownloadIfMissing}
                onInspect={handleInspectDataset}
              />
            )}

            {activeSection === 'preprocessing' && (
              <PreprocessingPanel
                config={preprocConfig}
                result={preprocResult}
                loadingConfig={preprocConfigLoading}
                running={preprocRunning}
                error={preprocError}
                onRunPreprocessing={handleRunPreprocessing}
              />
            )}

            {activeSection === 'lab' && (
              <ModelLabPanel
                modelAState={modelAState}
                modelBState={modelBState}
                onTrainA={() => handleTrainModel('model_a')}
                onTrainB={() => handleTrainModel('model_b')}
                onLoadEvalA={() => handleLoadEvaluation('model_a')}
                onLoadEvalB={() => handleLoadEvaluation('model_b')}
                onNavigate={setActiveSection}
              />
            )}

            {activeSection === 'model-a' && (
              <ModelWorkspacePanel
                modelLabel="Model A — MiniRocket + Ridge Classifier"
                architectureSummary="sktime MiniRocketMultivariate (10,000 kernels) + RidgeClassifier with validation alpha selection"
                evaluation={modelAState.evaluation}
                loadingEval={modelAState.loadingEval}
                training={modelAState.training}
                predicting={modelAState.predicting}
                error={modelAState.error}
                predictionResult={modelAState.predictionResult}
                onTrain={() => handleTrainModel('model_a')}
                onRefreshEvaluate={() => handleLoadEvaluation('model_a')}
                onPredict={(payload) => handlePredictModel('model_a', payload)}
              />
            )}

            {activeSection === 'model-b' && (
              <ModelWorkspacePanel
                modelLabel="Model B — CNN-LSTM"
                architectureSummary="PyTorch 1D-CNN + single-layer LSTM (CPU) with validation tuning and early stopping"
                evaluation={modelBState.evaluation}
                loadingEval={modelBState.loadingEval}
                training={modelBState.training}
                predicting={modelBState.predicting}
                error={modelBState.error}
                predictionResult={modelBState.predictionResult}
                onTrain={() => handleTrainModel('model_b')}
                onRefreshEvaluate={() => handleLoadEvaluation('model_b')}
                onPredict={(payload) => handlePredictModel('model_b', payload)}
              />
            )}

            {activeSection === 'comparison' && (
              <ComparisonPanel
                comparison={comparison}
                loading={comparisonLoading}
                error={comparisonError}
                onCompare={handleCompare}
              />
            )}

            {activeSection === 'prediction' && (
              <PredictionWorkspacePanel
                modelAState={modelAState}
                modelBState={modelBState}
                onPredictA={(payload) => handlePredictModel('model_a', payload)}
                onPredictB={(payload) => handlePredictModel('model_b', payload)}
                onNavigate={setActiveSection}
              />
            )}

            {activeSection === 'custom-upload' && <CustomUploadPanel />}
          </div>

          <DisclaimerBanner />
        </main>
      </div>
    </div>
  );
}

export default App;
