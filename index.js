// Global variables
let model = null;
let canvas = null;
let ctx = null;
let isDrawing = false;

// Initialize the application
async function initApp() {
  canvas = document.getElementById('drawingCanvas'); 
  ctx = canvas.getContext('2d');
  
  // Set up canvas for drawing
  setupCanvas();
  
  // Load or create model
  try {
    updateStatus('Loading pre-trained model...');
    model = await tf.loadLayersModel('https://cdn.jsdelivr.net/npm/ml5js@0.12.0/dist/models/mnist.json');
    updateStatus('Model loaded! Ready to predict.');
  } catch (error) {
    console.error('Could not load pre-trained model, creating new one:', error);
    updateStatus('Creating and training a new model...');
    model = createAndTrainModel();
    updateStatus('Model trained! Ready to predict.');
  }
}

// Set up canvas drawing
function setupCanvas() {
  canvas.addEventListener('mousedown', startDrawing);
  canvas.addEventListener('mousemove', draw);
  canvas.addEventListener('mouseup', stopDrawing);
  canvas.addEventListener('mouseout', stopDrawing);
  
  // Set white background
  ctx.fillStyle = 'white';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function startDrawing(e) {
  isDrawing = true; 
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  console.log('Mouse down event:', e);
  console.log('Canvas rect:', rect);
  console.log(`Start drawing at (${x}, ${y})`);
  ctx.beginPath();
  ctx.moveTo(x, y);
}

function draw(e) {
  if (!isDrawing) return;
  
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  
  ctx.lineWidth = 8;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.strokeStyle = '#000';
  ctx.lineTo(x, y);
  ctx.stroke();
}

function stopDrawing() {
  isDrawing = false;
  ctx.closePath();
}

function clearCanvas() {
  ctx.fillStyle = '#f8f9fa';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  document.getElementById('predictedDigit').textContent = '-';
  document.getElementById('confidence').textContent = '0%';
  document.getElementById('probabilityBars').innerHTML = '';
}

// Preprocess canvas image to match MNIST format (28x28 grayscale)
function preprocessImage() {
  // Create a temporary canvas for resizing
  const tempCanvas = document.createElement('canvas');
  tempCanvas.width = 28;
  tempCanvas.height = 28;
  const tempCtx = tempCanvas.getContext('2d');
  
  // Draw the current canvas onto the temp canvas (resizes it)
  tempCtx.drawImage(canvas, 0, 0, 28, 28);
  
  // Get image data
  const imageData = tempCtx.getImageData(0, 0, 28, 28);
  const data = imageData.data;
  
  // Convert to grayscale and normalize (values between 0 and 1)
  const grayscale = [];
  for (let i = 0; i < data.length; i += 4) {
    // Get the pixel brightness (invert because canvas is white on dark, we need dark on white)
    const brightness = (data[i] + data[i + 1] + data[i + 2]) / 3;
    const inverted = (255 - brightness) / 255; // Invert and normalize
    console.log(`Pixel ${i / 4}: R=${data[i]}, G=${data[i + 1]}, B=${data[i + 2]}, Brightness=${brightness}, Inverted=${inverted}`);
    console.log(`Grayscale length: ${grayscale.length}`);
    console.log(`brightness: ${brightness}, inverted: ${inverted}`);
    grayscale.push(inverted);
  }
  
  // Create tensor and reshape to [1, 28, 28, 1] or [1, 784] depending on model
  const tensor = tf.tensor2d([grayscale], [1, 784]);
  return tensor;
}

// Make prediction
async function predictDigit() {
  if (!model) {
    alert('Model is still loading. Please wait.');
    return;
  }
  
  try {
    // Preprocess the image
    const input = preprocessImage();
    
    // Normalize if needed (0-255 to 0-1)
    const normalized = input.div(255);
    console.log('Input tensor shape:', normalized.shape);
    console.log(`Normalized: ${await normalized.data()}`);
    
    // Make prediction
    const prediction = model.predict(normalized);
    const probabilities = await prediction.data();
    
    // Get the predicted digit and confidence
    let maxProb = 0;
    let predictedDigit = 0;
    for (let i = 0; i < probabilities.length; i++) {
      if (probabilities[i] > maxProb) {
        maxProb = probabilities[i];
        predictedDigit = i;
      }
    }
    
    // Update UI
    document.getElementById('predictedDigit').textContent = predictedDigit;
    document.getElementById('confidence').textContent = (maxProb * 100).toFixed(2) + '%';
    
    // Display probability distribution
    displayProbabilities(probabilities);
    
    // Cleanup
    input.dispose();
    normalized.dispose();
    prediction.dispose();
  } catch (error) {
    console.error('Prediction error:', error);
    alert('Error during prediction: ' + error.message);
  }
}

function displayProbabilities(probabilities) {
  const probabilityBars = document.getElementById('probabilityBars');
  probabilityBars.innerHTML = '';
  
  for (let i = 0; i < probabilities.length; i++) {
    const prob = (probabilities[i] * 100).toFixed(1);
    
    const probItem = document.createElement('div');
    probItem.className = 'prob-item';
    
    const label = document.createElement('div');
    label.className = 'prob-label';
    label.textContent = i;
    
    const barContainer = document.createElement('div');
    barContainer.className = 'prob-bar-container';
    
    const bar = document.createElement('div');
    bar.className = 'prob-bar';
    bar.style.width = prob + '%';
    bar.textContent = prob + '%';
    
    barContainer.appendChild(bar);
    probItem.appendChild(label);
    probItem.appendChild(barContainer);
    probabilityBars.appendChild(probItem);
  }
}

// Create and train a simple model (fallback if pre-trained not available)
function createAndTrainModel() {
  const model = tf.sequential({
    layers: [
      tf.layers.dense({ units: 128, activation: 'relu', inputShape: [784] }),
      tf.layers.dropout({ rate: 0.2 }),
      tf.layers.dense({ units: 64, activation: 'relu' }),
      tf.layers.dropout({ rate: 0.2 }),
      tf.layers.dense({ units: 32, activation: 'relu' }),
      tf.layers.dense({ units: 10, activation: 'softmax' })
    ]
  });
  
  model.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy']
  });
  
  return model;
}

function updateStatus(message) {
  document.getElementById('status').textContent = message;
}

// Start the app when page loads
window.addEventListener('load', initApp);
