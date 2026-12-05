// ==========================================================================
// GUSL-Dehaze Interactive Testing Studio Logic
// ==========================================================================

document.addEventListener('DOMContentLoaded', () => {
  // Elements
  const modelSelect = document.getElementById('modelSelect');
  const systemStatus = document.getElementById('systemStatus');
  const statusText = document.getElementById('statusText');

  const presetGallery = document.getElementById('presetGallery');
  const hazyDropzone = document.getElementById('hazyDropzone');
  const hazyFileInput = document.getElementById('hazyFileInput');
  const hazyDropzoneContent = document.getElementById('hazyDropzoneContent');
  const hazyPreviewContainer = document.getElementById('hazyPreviewContainer');
  const hazyPreviewImg = document.getElementById('hazyPreviewImg');
  const btnClearHazy = document.getElementById('btnClearHazy');

  const clearDropzone = document.getElementById('clearDropzone');
  const clearFileInput = document.getElementById('clearFileInput');
  const clearDropzoneContent = document.getElementById('clearDropzoneContent');
  const clearPreviewContainer = document.getElementById('clearPreviewContainer');
  const clearPreviewImg = document.getElementById('clearPreviewImg');
  const btnClearClear = document.getElementById('btnClearClear');

  const btnDehaze = document.getElementById('btnDehaze');
  const resultsSection = document.getElementById('resultsSection');
  const latencyBadge = document.getElementById('latencyBadge');
  const metricsRow = document.getElementById('metricsRow');

  // Metrics
  const metricDehazedPsnr = document.getElementById('metricDehazedPsnr');
  const metricPsnrGain = document.getElementById('metricPsnrGain');
  const metricDehazedSsim = document.getElementById('metricDehazedSsim');
  const metricSsimGain = document.getElementById('metricSsimGain');
  const metricMse = document.getElementById('metricMse');
  const metricOmega = document.getElementById('metricOmega');
  const metricLight = document.getElementById('metricLight');

  // Views & Toggles
  const btnSliderView = document.getElementById('btnSliderView');
  const btnSideView = document.getElementById('btnSideView');
  const btnPipelineView = document.getElementById('btnPipelineView');
  const sliderViewContainer = document.getElementById('sliderViewContainer');
  const sideViewContainer = document.getElementById('sideViewContainer');
  const pipelineViewContainer = document.getElementById('pipelineViewContainer');

  // Slider Elements
  const comparisonSlider = document.getElementById('comparisonSlider');
  const sliderOverlay = document.getElementById('sliderOverlay');
  const sliderHandle = document.getElementById('sliderHandle');
  const sliderImgBefore = document.getElementById('sliderImgBefore');
  const sliderImgAfter = document.getElementById('sliderImgAfter');

  // Side by Side
  const sideImgHazy = document.getElementById('sideImgHazy');
  const sideImgDehazed = document.getElementById('sideImgDehazed');
  const sideImgClear = document.getElementById('sideImgClear');
  const sideCardClear = document.getElementById('sideCardClear');

  // Pipeline Maps
  const mapDarkChannel = document.getElementById('mapDarkChannel');
  const mapTransmission = document.getElementById('mapTransmission');
  const mapPreliminaryDcp = document.getElementById('mapPreliminaryDcp');
  const mapFinalDehazed = document.getElementById('mapFinalDehazed');

  const btnDownload = document.getElementById('btnDownload');

  // App State
  let selectedHazyFile = null;
  let selectedClearFile = null;
  let selectedPreset = null;
  let isDraggingSlider = false;

  // 1. Initialize Models
  async function initModels() {
    try {
      const res = await fetch('/api/models');
      const data = await res.json();
      modelSelect.innerHTML = '';
      data.models.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m;
        opt.textContent = m;
        if (m === data.current_model) opt.selected = true;
        modelSelect.appendChild(opt);
      });
      statusText.textContent = `Ready (${data.current_model})`;
    } catch (err) {
      console.error('Failed to load models:', err);
      statusText.textContent = 'Error loading models';
    }
  }

  modelSelect.addEventListener('change', async () => {
    const chosen = modelSelect.value;
    statusText.textContent = `Loading ${chosen}...`;
    try {
      const res = await fetch('/api/select_model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_name: chosen })
      });
      const data = await res.json();
      if (data.success) {
        statusText.textContent = `Active: ${chosen}`;
      } else {
        alert('Failed to switch model: ' + data.error);
      }
    } catch (err) {
      alert('Error switching model');
    }
  });

  // 2. Initialize Preset Samples Gallery
  async function initPresets() {
    try {
      const res = await fetch('/api/samples');
      const samples = await res.json();
      presetGallery.innerHTML = '';
      if (!samples || samples.length === 0) {
        presetGallery.innerHTML = '<div class="preset-loading">No sample files found.</div>';
        return;
      }
      samples.forEach((s, idx) => {
        const card = document.createElement('div');
        card.className = 'preset-card';
        card.innerHTML = `
          <div class="preset-thumb-wrap">
            <img src="${s.hazy_url}" class="preset-thumb" alt="${s.title}">
          </div>
          <div class="preset-title">${s.title}</div>
        `;
        card.addEventListener('click', () => selectPreset(s, card));
        presetGallery.appendChild(card);
      });
    } catch (err) {
      presetGallery.innerHTML = '<div class="preset-loading">Failed to load presets.</div>';
    }
  }

  function selectPreset(preset, cardEl) {
    document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('active'));
    cardEl.classList.add('active');

    selectedPreset = preset;
    selectedHazyFile = null;
    selectedClearFile = null;

    // Show Hazy Preview
    hazyPreviewImg.src = preset.hazy_url;
    hazyDropzoneContent.classList.add('hidden');
    hazyPreviewContainer.classList.remove('hidden');

    // Show Clear Preview if present
    if (preset.clear_url) {
      clearPreviewImg.src = preset.clear_url;
      clearDropzoneContent.classList.add('hidden');
      clearPreviewContainer.classList.remove('hidden');
    } else {
      clearDropzoneContent.classList.remove('hidden');
      clearPreviewContainer.classList.add('hidden');
    }

    updateDehazeButton();
  }

  // 3. Dropzone & File Handling
  function setupDropzone(dropzone, input, previewContainer, previewImg, contentBox, onSelect) {
    dropzone.addEventListener('click', (e) => {
      if (e.target.closest('.btn-clear')) return;
      input.click();
    });

    ['dragenter', 'dragover'].forEach(name => {
      dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        dropzone.classList.add('drag-over');
      });
    });

    ['dragleave', 'drop'].forEach(name => {
      dropzone.addEventListener(name, (e) => {
        e.preventDefault();
        dropzone.classList.remove('drag-over');
      });
    });

    dropzone.addEventListener('drop', (e) => {
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
      }
    });

    input.addEventListener('change', () => {
      if (input.files && input.files[0]) {
        handleFile(input.files[0]);
      }
    });

    function handleFile(file) {
      const reader = new FileReader();
      reader.onload = (e) => {
        previewImg.src = e.target.result;
        contentBox.classList.add('hidden');
        previewContainer.classList.remove('hidden');
        onSelect(file);
      };
      reader.readAsDataURL(file);
    }
  }

  setupDropzone(hazyDropzone, hazyFileInput, hazyPreviewContainer, hazyPreviewImg, hazyDropzoneContent, (file) => {
    selectedHazyFile = file;
    selectedPreset = null;
    document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('active'));
    updateDehazeButton();
  });

  setupDropzone(clearDropzone, clearFileInput, clearPreviewContainer, clearPreviewImg, clearDropzoneContent, (file) => {
    selectedClearFile = file;
  });

  btnClearHazy.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedHazyFile = null;
    selectedPreset = null;
    hazyFileInput.value = '';
    hazyDropzoneContent.classList.remove('hidden');
    hazyPreviewContainer.classList.add('hidden');
    document.querySelectorAll('.preset-card').forEach(c => c.classList.remove('active'));
    updateDehazeButton();
  });

  btnClearClear.addEventListener('click', (e) => {
    e.stopPropagation();
    selectedClearFile = null;
    clearFileInput.value = '';
    clearDropzoneContent.classList.remove('hidden');
    clearPreviewContainer.classList.add('hidden');
    if (selectedPreset) selectedPreset.clear_url = null;
  });

  function updateDehazeButton() {
    btnDehaze.disabled = !(selectedHazyFile || (selectedPreset && selectedPreset.hazy_url));
  }

  // 4. Dehaze Pipeline Execution
  btnDehaze.addEventListener('click', async () => {
    btnDehaze.disabled = true;
    const originalText = btnDehaze.innerHTML;
    btnDehaze.innerHTML = '<span class="pulse-dot"></span><span>Running GUSL-Dehaze Pipeline...</span>';

    const formData = new FormData();
    if (selectedHazyFile) {
      formData.append('hazy_file', selectedHazyFile);
    } else if (selectedPreset) {
      formData.append('sample_url', selectedPreset.hazy_url);
    }

    if (selectedClearFile) {
      formData.append('clear_file', selectedClearFile);
    } else if (selectedPreset && selectedPreset.clear_url) {
      formData.append('clear_url', selectedPreset.clear_url);
    }

    try {
      const res = await fetch('/api/dehaze', {
        method: 'POST',
        body: formData
      });
      const data = await res.json();

      if (!data.success) {
        alert('Dehaze Error: ' + (data.error || 'Failed to process'));
        return;
      }

      displayResults(data);
    } catch (err) {
      alert('Network/Server error during dehazing: ' + err.message);
    } finally {
      btnDehaze.disabled = false;
      btnDehaze.innerHTML = originalText;
    }
  });

  function displayResults(data) {
    resultsSection.classList.remove('hidden');
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Latency
    latencyBadge.textContent = `⚡ Latency: ${data.latency_ms} ms (${data.model_used})`;

    // Metrics
    if (data.metrics) {
      metricsRow.classList.remove('hidden');
      metricDehazedPsnr.textContent = `${data.metrics.dehazed_psnr} dB`;
      metricPsnrGain.textContent = `+${data.metrics.psnr_gain} dB gain`;
      metricDehazedSsim.textContent = `${data.metrics.dehazed_ssim}`;
      metricSsimGain.textContent = `+${data.metrics.ssim_gain} SSIM gain`;
      metricMse.textContent = `${data.metrics.mse}`;
    } else {
      metricsRow.classList.remove('hidden');
      metricDehazedPsnr.textContent = '-- (No GT)';
      metricPsnrGain.textContent = 'Upload GT to compare';
      metricDehazedSsim.textContent = '-- (No GT)';
      metricSsimGain.textContent = 'Upload GT to compare';
      metricMse.textContent = '--';
    }

    // Physical Parameters
    metricOmega.textContent = `${data.parameters.omega}`;
    metricLight.textContent = `[${data.parameters.atmospheric_light.join(', ')}]`;

    // 1. Slider Images
    sliderImgBefore.src = data.images.hazy;
    sliderImgAfter.src = data.images.dehazed;
    setSliderPosition(50);

    // 2. Side-by-Side Images
    sideImgHazy.src = data.images.hazy;
    sideImgDehazed.src = data.images.dehazed;
    if (data.images.clear) {
      sideImgClear.src = data.images.clear;
      sideCardClear.classList.remove('hidden');
    } else {
      sideCardClear.classList.add('hidden');
    }

    // 3. Green Pipeline Decomposition Maps
    mapDarkChannel.src = data.images.dark_channel;
    mapTransmission.src = data.images.transmission;
    mapPreliminaryDcp.src = data.images.preliminary_dcp;
    mapFinalDehazed.src = data.images.dehazed;

    // 4. Download link
    btnDownload.href = data.images.dehazed;
  }

  // 5. Interactive Split Slider Logic
  function setSliderPosition(percentage) {
    percentage = Math.max(0, Math.min(100, percentage));
    sliderOverlay.style.width = `${percentage}%`;
    sliderHandle.style.left = `${percentage}%`;
  }

  function onSliderMove(e) {
    if (!isDraggingSlider) return;
    const rect = comparisonSlider.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const x = clientX - rect.left;
    const pct = (x / rect.width) * 100;
    setSliderPosition(pct);
  }

  comparisonSlider.addEventListener('mousedown', (e) => {
    isDraggingSlider = true;
    onSliderMove(e);
  });

  window.addEventListener('mousemove', onSliderMove);
  window.addEventListener('mouseup', () => { isDraggingSlider = false; });

  comparisonSlider.addEventListener('touchstart', (e) => {
    isDraggingSlider = true;
    onSliderMove(e);
  });

  window.addEventListener('touchmove', onSliderMove);
  window.addEventListener('touchend', () => { isDraggingSlider = false; });

  // 6. View Tabs Toggle
  btnSliderView.addEventListener('click', () => switchView('slider'));
  btnSideView.addEventListener('click', () => switchView('side'));
  btnPipelineView.addEventListener('click', () => switchView('pipeline'));

  function switchView(viewName) {
    btnSliderView.classList.toggle('active', viewName === 'slider');
    btnSideView.classList.toggle('active', viewName === 'side');
    btnPipelineView.classList.toggle('active', viewName === 'pipeline');

    sliderViewContainer.classList.toggle('hidden', viewName !== 'slider');
    sideViewContainer.classList.toggle('hidden', viewName !== 'side');
    pipelineViewContainer.classList.toggle('hidden', viewName !== 'pipeline');
  }

  // Initial Load
  initModels();
  initPresets();
});
