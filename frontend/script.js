const SAMPLE_MANIFEST_PATH = 'samples/manifest.json';
const API_BASE = (window.APP_CONFIG && window.APP_CONFIG.apiBase) || window.location.origin;

const library = document.getElementById('clip-library');
const uploadInput = document.getElementById('file-input');
const previewAudio = document.getElementById('clip-preview');
const selectedLabel = document.getElementById('selected-label');
const predictButton = document.getElementById('predict-button');
const statusOutput = document.getElementById('status-output');
const resultsSection = document.getElementById('results');
const primaryPrediction = document.getElementById('primary-prediction');
const secondaryPrediction = document.getElementById('secondary-prediction');

let selectedSample = null;
let selectedButton = null;
let uploadedFile = null;
let selectionType = null;
let previewUrl = null;

init();

async function init() {
  await loadSampleLibrary();
  setStatus('Idle');
}

uploadInput.addEventListener('change', () => {
  if (!uploadInput.files.length) {
    return;
  }
  const file = uploadInput.files[0];
  selectionType = 'upload';
  uploadedFile = file;
  selectedSample = null;
  unselectSampleCard();
  const url = URL.createObjectURL(file);
  setPreview(url, file.name, true);
});

predictButton.addEventListener('click', async () => {
  try {
    predictButton.disabled = true;
    setStatus('Sending clip to the model…');
    const clipFile = await resolveClipFile();
    const payload = new FormData();
    payload.append('file', clipFile);

    const url = new URL('/predict', API_BASE);
    url.searchParams.set('topk', '2');
    const response = await fetch(url, {
      method: 'POST',
      body: payload,
    });

    if (!response.ok) {
      const detail = await parseError(response);
      throw new Error(detail || `Request failed (${response.status})`);
    }

    const data = await response.json();
    renderPrediction(data);
    setStatus('Prediction ready');
  } catch (error) {
    console.error(error);
    setStatus(error.message || 'Prediction failed');
  } finally {
    predictButton.disabled = !hasClipSelected();
  }
});

function setStatus(message) {
  statusOutput.textContent = message;
}

function hasClipSelected() {
  return (selectionType === 'upload' && Boolean(uploadedFile)) || (selectionType === 'sample' && Boolean(selectedSample));
}

function setPreview(src, label, isObjectUrl = false) {
  if (previewUrl && previewUrl.revokable) {
    URL.revokeObjectURL(previewUrl.url);
  }
  previewUrl = { url: src, revokable: isObjectUrl };
  previewAudio.src = src;
  selectedLabel.textContent = label;
  predictButton.disabled = false;
  resultsSection.hidden = true;
}

async function loadSampleLibrary() {
  try {
    const response = await fetch(SAMPLE_MANIFEST_PATH, { cache: 'no-store' });
    if (!response.ok) {
      throw new Error('no manifest');
    }
    const samples = await response.json();
    if (!Array.isArray(samples) || samples.length === 0) {
      showEmptyLibrary();
      return;
    }
    samples.forEach((sample) => {
      if (!sample || !sample.file) {
        return;
      }
      const normalizedSample = {
        ...sample,
        assetUrl: resolveAssetUrl(sample.file),
      };
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'clip-card';
      button.innerHTML = `
        <span class="title">${sample.title || 'Untitled clip'}</span>
        <span class="description">${sample.description || ''}</span>
      `;
      button.addEventListener('click', () => {
        selectionType = 'sample';
        selectedSample = normalizedSample;
        uploadedFile = null;
        selectSampleCard(button);
        uploadInput.value = '';
        setPreview(normalizedSample.assetUrl, normalizedSample.title || normalizedSample.id || 'Sample clip');
      });
      library.appendChild(button);
    });
  } catch (error) {
    console.warn('Failed to load sample manifest', error);
    showEmptyLibrary();
  }
}

function showEmptyLibrary() {
  const message = document.createElement('p');
  message.className = 'hint';
  message.textContent = 'No curated clips yet. Add WAV files under frontend/samples/ and update manifest.json.';
  library.replaceChildren(message);
}

function selectSampleCard(button) {
  if (selectedButton) {
    selectedButton.classList.remove('selected');
  }
  selectedButton = button;
  if (selectedButton) {
    selectedButton.classList.add('selected');
  }
}

function unselectSampleCard() {
  if (selectedButton) {
    selectedButton.classList.remove('selected');
    selectedButton = null;
  }
}

async function resolveClipFile() {
  if (selectionType === 'upload' && uploadedFile) {
    return uploadedFile;
  }
  if (selectionType === 'sample' && selectedSample) {
    const response = await fetch(selectedSample.assetUrl || selectedSample.file);
    if (!response.ok) {
      throw new Error('Sample clip unavailable. Refresh and try again.');
    }
    const blob = await response.blob();
    const filePath = selectedSample.file || selectedSample.assetUrl || '';
    const filename = filePath.split('/').pop() || `${selectedSample.id || 'sample'}.wav`;
    return new File([blob], filename, { type: blob.type || 'audio/wav' });
  }
  throw new Error('Pick a clip or upload a WAV first.');
}

function renderPrediction(data) {
  if (!data) {
    primaryPrediction.textContent = 'No response from API';
    secondaryPrediction.textContent = '';
    resultsSection.hidden = false;
    return;
  }
  const topk = Array.isArray(data.topk) ? data.topk : [];
  const first = topk[0]?.label || data.prediction;
  const second = topk[1]?.label;
  primaryPrediction.textContent = first || 'No prediction returned';
  secondaryPrediction.textContent = second ? `Runner up: ${second}` : 'Runner up not available.';
  resultsSection.hidden = false;
}

async function parseError(response) {
  try {
    const data = await response.json();
    return data.detail || JSON.stringify(data);
  } catch (error) {
    return null;
  }
}

function resolveAssetUrl(value) {
  try {
    return new URL(value, window.location.href).toString();
  } catch (error) {
    return value;
  }
}
