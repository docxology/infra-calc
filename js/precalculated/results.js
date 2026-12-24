
// Pre-calculated results from Python
const preCalculatedResults = {
  "monthly_revenue": 1728.0,
  "monthly_costs": {
    "hardware_depreciation": 2819.4444444444443,
    "electricity_cost_monthly": 64.8,
    "maintenance_cost": 50,
    "total_monthly_cost": 2934.2444444444445,
    "total_hardware_cost": 101500,
    "gpu_cost": 100000,
    "power_consumption": 1200
  },
  "profitability": {
    "monthly_profit": -1206.2444444444445,
    "profit_margin": -69.80581275720165,
    "break_even_time_months": 62.91842301016613,
    "roi": -42.78305418719212
  },
  "price_frontier": {
    "utilization_rates": [
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      19,
      20,
      21,
      22,
      23,
      24
    ],
    "min_prices": [
      0.39928395061728394,
      0.200016975308642,
      0.1335946502057613,
      0.10038348765432098,
      0.08045679012345679,
      0.06717232510288065,
      0.05768342151675485,
      0.05056674382716049,
      0.045031550068587105,
      0.040603395061728394,
      0.03698035914702581,
      0.03396116255144033,
      0.03140645773979107,
      0.029216710758377423,
      0.027318930041152264,
      0.025658371913580245,
      0.024193173565722585,
      0.02289077503429355,
      0.021725471085120206,
      0.020676697530864197,
      0.019727807172251616,
      0.018865179573512907,
      0.01807756307031669,
      0.017355581275720164
    ],
    "break_even_times": [
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null,
      null
    ]
  },
  "profit_over_time": {
    "months": [
      0,
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      19,
      20,
      21,
      22,
      23,
      24,
      25,
      26,
      27,
      28,
      29,
      30,
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46,
      47,
      48,
      49,
      50,
      51,
      52,
      53,
      54,
      55,
      56,
      57,
      58,
      59,
      60
    ],
    "cumulative_profit": [
      -101500,
      -99886.8,
      -98273.6,
      -96660.40000000001,
      -95047.20000000001,
      -93434.00000000001,
      -91820.80000000002,
      -90207.60000000002,
      -88594.40000000002,
      -86981.20000000003,
      -85368.00000000003,
      -83754.80000000003,
      -82141.60000000003,
      -80528.40000000004,
      -78915.20000000004,
      -77302.00000000004,
      -75688.80000000005,
      -74075.60000000005,
      -72462.40000000005,
      -70849.20000000006,
      -69236.00000000006,
      -67622.80000000006,
      -66009.60000000006,
      -64396.40000000007,
      -62783.20000000007,
      -61170.00000000007,
      -59556.800000000076,
      -57943.60000000008,
      -56330.40000000008,
      -54717.200000000084,
      -53104.00000000009,
      -51490.80000000009,
      -49877.60000000009,
      -48264.400000000096,
      -46651.2000000001,
      -45038.0000000001,
      -43424.800000000105,
      -143311.6000000001,
      -141698.40000000008,
      -140085.20000000007,
      -138472.00000000006,
      -136858.80000000005,
      -135245.60000000003,
      -133632.40000000002,
      -132019.2,
      -130406.00000000001,
      -128792.80000000002,
      -127179.60000000002,
      -125566.40000000002,
      -123953.20000000003,
      -122340.00000000003,
      -120726.80000000003,
      -119113.60000000003,
      -117500.40000000004,
      -115887.20000000004,
      -114274.00000000004,
      -112660.80000000005,
      -111047.60000000005,
      -109434.40000000005,
      -107821.20000000006,
      -106208.00000000006
    ],
    "cumulative_cost": [
      101500,
      101614.8,
      101729.6,
      101844.40000000001,
      101959.20000000001,
      102074.00000000001,
      102188.80000000002,
      102303.60000000002,
      102418.40000000002,
      102533.20000000003,
      102648.00000000003,
      102762.80000000003,
      102877.60000000003,
      102992.40000000004,
      103107.20000000004,
      103222.00000000004,
      103336.80000000005,
      103451.60000000005,
      103566.40000000005,
      103681.20000000006,
      103796.00000000006,
      103910.80000000006,
      104025.60000000006,
      104140.40000000007,
      104255.20000000007,
      104370.00000000007,
      104484.80000000008,
      104599.60000000008,
      104714.40000000008,
      104829.20000000008,
      104944.00000000009,
      105058.80000000009,
      105173.6000000001,
      105288.4000000001,
      105403.2000000001,
      105518.0000000001,
      105632.8000000001,
      207247.6000000001,
      207362.40000000008,
      207477.20000000007,
      207592.00000000006,
      207706.80000000005,
      207821.60000000003,
      207936.40000000002,
      208051.2,
      208166.0,
      208280.8,
      208395.59999999998,
      208510.39999999997,
      208625.19999999995,
      208739.99999999994,
      208854.79999999993,
      208969.59999999992,
      209084.3999999999,
      209199.1999999999,
      209313.99999999988,
      209428.79999999987,
      209543.59999999986,
      209658.39999999985,
      209773.19999999984,
      209887.99999999983
    ],
    "cumulative_revenue": [
      0,
      1728.0,
      3456.0,
      5184.0,
      6912.0,
      8640.0,
      10368.0,
      12096.0,
      13824.0,
      15552.0,
      17280.0,
      19008.0,
      20736.0,
      22464.0,
      24192.0,
      25920.0,
      27648.0,
      29376.0,
      31104.0,
      32832.0,
      34560.0,
      36288.0,
      38016.0,
      39744.0,
      41472.0,
      43200.0,
      44928.0,
      46656.0,
      48384.0,
      50112.0,
      51840.0,
      53568.0,
      55296.0,
      57024.0,
      58752.0,
      60480.0,
      62208.0,
      63936.0,
      65664.0,
      67392.0,
      69120.0,
      70848.0,
      72576.0,
      74304.0,
      76032.0,
      77760.0,
      79488.0,
      81216.0,
      82944.0,
      84672.0,
      86400.0,
      88128.0,
      89856.0,
      91584.0,
      93312.0,
      95040.0,
      96768.0,
      98496.0,
      100224.0,
      101952.0,
      103680.0
    ]
  },
  "gpu_thread_data": {
    "llm_sizes": [
      7,
      13,
      20,
      30,
      65,
      70,
      105,
      175
    ],
    "vram_requirements": {
      "7": 14,
      "13": 26,
      "20": 40,
      "30": 60,
      "65": 130,
      "70": 140,
      "105": 210,
      "175": 350
    },
    "max_threads_by_model": {
      "NVIDIA RTX 5090": [
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0
      ],
      "NVIDIA RTX 5080": [
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0
      ],
      "NVIDIA H100": [
        5,
        3,
        2,
        1,
        0,
        0,
        0,
        0
      ],
      "NVIDIA H200 (SXM)": [
        10,
        5,
        3,
        2,
        1,
        1,
        0,
        0
      ],
      "NVIDIA GB200 (Blackwell)": [
        13,
        7,
        4,
        3,
        1,
        1,
        0,
        0
      ]
    }
  },
  "selected_gpu_model": {
    "name": "NVIDIA GB200 (Blackwell)",
    "cost": 100000,
    "memory_gb": 192,
    "power_w": 1200
  },
  "constrained_threads": 4
};

// Function to update UI with pre-calculated results
function loadPreCalculatedResults() {
    // Add animation classes for smooth transitions
    document.querySelectorAll('.result-item').forEach(item => {
        item.classList.add('animate-in');
    });
    
    // Update revenue and costs with animated counting
    animateCounter('monthly-revenue', 0, preCalculatedResults.monthly_revenue);
    animateCounter('monthly-costs', 0, preCalculatedResults.monthly_costs.total_monthly_cost);
    animateCounter('monthly-profit', 0, preCalculatedResults.profitability.monthly_profit);
    animateCounter('profit-margin', 0, preCalculatedResults.profitability.profit_margin);
    
    // Break-even analysis
    const breakEvenTime = preCalculatedResults.profitability.break_even_time_months;
    document.getElementById('breakeven-time').textContent = Number.isFinite(breakEvenTime)
        ? Math.floor(breakEvenTime) + ' months'
        : 'Never';
    const lifetimeRoi = preCalculatedResults.profitability.roi;
    const lifetimeRoiAvailable = Number.isFinite(lifetimeRoi);
    document.getElementById('lifetime-roi').hidden = !lifetimeRoiAvailable;
    document.getElementById('lifetime-roi-unavailable').hidden = lifetimeRoiAvailable;
    if (lifetimeRoiAvailable) {
        animateCounter('lifetime-roi', 0, lifetimeRoi);
    }
    
    // Set form values to match the calculation parameters
    document.getElementById('charge-per-minute').value = 0.02;
    document.getElementById('utilization-rate').value = 12;
    document.getElementById('concurrent-threads').value = 4;
    document.getElementById('llm-size').value = 70;
    document.getElementById('vram-required').value = 40;
    document.getElementById('gpu-cost').value = 3000;
    document.getElementById('cpu-cost').value = 500;
    document.getElementById('ram-cost').value = 300;
    document.getElementById('other-hardware').value = 700;
    document.getElementById('hardware-lifespan').value = 3;
    document.getElementById('electricity-cost').value = 0.15;
    document.getElementById('power-consumption').value = 800;
    document.getElementById('maintenance-cost').value = 50;
    
    // Update ROI calculator UI elements with animated transitions
    document.getElementById('roi-utilization-value').textContent = 12;
    document.getElementById('roi-utilization').value = 12;
    document.getElementById('roi-price-value').textContent = 0.02;
    document.getElementById('roi-price').value = 0.02;
    document.getElementById('roi-threads-value').textContent = 4;
    document.getElementById('roi-threads').value = 4;
    
    const roi = preCalculatedResults.profitability.roi;
    const roiAvailable = Number.isFinite(roi);
    document.getElementById('roi-reading').hidden = !roiAvailable;
    document.getElementById('roi-unavailable').hidden = roiAvailable;
    document.getElementById('roi-breakeven').textContent = '5 years, 2 months';
    
    // Set ROI meter fill with animation
    const roiMeterFill = document.getElementById('roi-meter-fill');
    if (roiAvailable) {
        document.getElementById('roi-value').textContent = roi.toFixed(1);
        const roiPercentage = Math.min(Math.max(roi / 200, 0), 1) * 100;
        roiMeterFill.style.backgroundColor = roi > 0 ? '#4CAF50' : '#F44336';
        
        // Animate the ROI meter fill
        setTimeout(() => {
            roiMeterFill.style.width = roiPercentage + '%';
        }, 300);
    } else {
        roiMeterFill.style.width = '0%';
        roiMeterFill.style.backgroundColor = '';
    }
    
    // Display GPU model and VRAM constraints info
    if (preCalculatedResults.selected_gpu_model) {
        const gpuModel = preCalculatedResults.selected_gpu_model;
        
        // Create or update GPU info section
        let gpuInfoDiv = document.getElementById('gpu-info-section');
        if (!gpuInfoDiv) {
            gpuInfoDiv = document.createElement('div');
            gpuInfoDiv.id = 'gpu-info-section';
            gpuInfoDiv.className = 'result-card';
            
            const resultsPanel = document.querySelector('.results-panel');
            if (resultsPanel) {
                resultsPanel.insertBefore(gpuInfoDiv, resultsPanel.firstChild);
            }
        }
        
        // Update GPU info content
        gpuInfoDiv.innerHTML = `
            <h3>GPU Model Information</h3>
            <div class="gpu-info-container">
                <div class="gpu-specs">
                    <div class="gpu-model-name">${gpuModel.name}</div>
                    <div class="gpu-specs-details">
                        <div class="spec-item">
                            <span class="spec-label">Memory:</span>
                            <span class="spec-value">${gpuModel.memory_gb} GB</span>
                        </div>
                        <div class="spec-item">
                            <span class="spec-label">Cost:</span>
                            <span class="spec-value">$${gpuModel.cost.toLocaleString()}</span>
                        </div>
                        <div class="spec-item">
                            <span class="spec-label">Power:</span>
                            <span class="spec-value">${gpuModel.power_w} W</span>
                        </div>
                    </div>
                </div>
                <div class="gpu-constraint-info">
                    <div class="constraint-item">
                        <span class="constraint-label">Model VRAM Requirement:</span>
                        <span class="constraint-value">40 GB</span>
                    </div>
                    <div class="constraint-item">
                        <span class="constraint-label">Desired Threads:</span>
                        <span class="constraint-value">4</span>
                    </div>
                    <div class="constraint-item">
                        <span class="constraint-label">Hardware Constrained Threads:</span>
                        <span class="constraint-value">${preCalculatedResults.constrained_threads}</span>
                    </div>
                </div>
            </div>
        `;
    }
}

// Animation function for counting up numbers
function animateCounter(elementId, start, end) {
    const element = document.getElementById(elementId);
    if (!element) return;
    
    const duration = 1500; // milliseconds
    const startTime = performance.now();
    const isPercentage = elementId.includes('roi') || elementId.includes('margin');
    const prefix = elementId.includes('revenue') || elementId.includes('cost') || elementId.includes('profit') ? '$' : '';
    const suffix = isPercentage ? '%' : '';
    const decimals = isPercentage || elementId.includes('roi') ? 1 : 2;
    
    function updateNumber(timestamp) {
        const elapsed = timestamp - startTime;
        const progress = Math.min(elapsed / duration, 1);
        
        // Easing function for smoother animation
        const eased = progress < 0.5 ? 4 * progress * progress * progress : 
                      1 - Math.pow(-2 * progress + 2, 3) / 2;
                      
        const currentValue = start + (end - start) * eased;
        element.textContent = `${prefix}${currentValue.toFixed(decimals)}${suffix}`;
        
        if (progress < 1) {
            requestAnimationFrame(updateNumber);
        }
    }
    
    requestAnimationFrame(updateNumber);
}

// Replace chart images with pre-generated PNGs and handle responsive behavior
function loadChartImages() {
    // Get chart containers
    const chartContainers = document.querySelectorAll('.chart-card');
    
    // Map of canvas IDs to image paths
    const chartImageMap = {
        'profit-chart': 'visualizations/profit_over_time.png',
        'cost-breakdown-chart': 'visualizations/cost_breakdown.png',
        'price-frontier-chart': 'visualizations/price_frontier.png'
    };
    
    // Add new GPU-related chart images to the map
    const gpuChartImageMap = {
        'gpu-memory-threads': 'visualizations/gpu_memory_threads.png',
        'llm-size-threads': 'visualizations/llm_size_threads.png',
        'gpu-cost-efficiency': 'visualizations/gpu_cost_efficiency.png'
    };
    
    // Merge all charts
    Object.assign(chartImageMap, gpuChartImageMap);
    
    // Replace each canvas with its corresponding image
    chartContainers.forEach(container => {
        const canvas = container.querySelector('canvas');
        if (canvas && chartImageMap[canvas.id]) {
            replaceCanvasWithImage(canvas, chartImageMap[canvas.id]);
            
            // Add fade-in animation class
            container.classList.add('fade-in');
        }
    });
    
    // Add GPU visualization section
    const resultsPanel = document.querySelector('.results-panel');
    if (resultsPanel) {
        // Create GPU visualizations section header
        const gpuHeader = document.createElement('h2');
        gpuHeader.className = 'section-title fade-in';
        gpuHeader.textContent = 'GPU Model Analysis';
        resultsPanel.appendChild(gpuHeader);
        
        // Add GPU visualization cards
        const gpuVisKeys = Object.keys(gpuChartImageMap);
        const gpuVisTitles = {
            'gpu-memory-threads': 'GPU Memory & Maximum Threads',
            'llm-size-threads': 'LLM Size vs Available Threads',
            'gpu-cost-efficiency': 'GPU Cost Efficiency'
        };
        
        const gpuVisDescriptions = {
            'gpu-memory-threads': 'Comparison of GPU memory capacity and the maximum concurrent threads possible for the current model size.',
            'llm-size-threads': 'How different LLM sizes affect the number of concurrent threads each GPU can handle.',
            'gpu-cost-efficiency': 'Cost per thread analysis showing which GPUs provide the best value for running this workload.'
        };
        
        gpuVisKeys.forEach(chartId => {
            const card = document.createElement('div');
            card.className = 'result-card chart-card fade-in';
            card.innerHTML = `
                <h3>${gpuVisTitles[chartId]}</h3>
                <div class="chart-container">
                    <img src="${gpuChartImageMap[chartId]}" class="pre-generated-chart" alt="${gpuVisTitles[chartId]}">
                </div>
                <p class="chart-description">${gpuVisDescriptions[chartId]}</p>
            `;
            
            resultsPanel.appendChild(card);
        });
    }
}

// Helper function to replace a canvas with an image
function replaceCanvasWithImage(canvas, imagePath) {
    if (!canvas) return;
    
    const img = new Image();
    img.className = 'pre-generated-chart';
    img.alt = canvas.id.replace('-chart', '').replace('-', ' ');
    
    // Set responsive behavior
    img.style.width = '100%';
    img.style.height = 'auto';
    img.style.maxWidth = '100%';
    img.style.maxHeight = '600px';
    img.style.objectFit = 'contain';
    
    // Add transition for smooth loading
    img.style.transition = 'opacity 0.3s ease';
    img.style.opacity = '0';
    
    // Only replace the canvas once the image has loaded
    img.onload = function() {
        const parent = canvas.parentNode;
        if (!parent) return;
        parent.replaceChild(img, canvas);
        setTimeout(() => { img.style.opacity = '1'; }, 50);
    };
    
    img.onerror = function() {
        console.warn(`Image ${imagePath} not found; keeping the interactive chart`);
    };
    
    img.src = imagePath;
}

// Helper function to check if a file exists (for animations)
function fileExists(url) {
    var http = new XMLHttpRequest();
    http.open('HEAD', url, false);
    try {
        http.send();
        return http.status !== 404;
    } catch(e) {
        return false;
    }
}

// Add CSS for animations and transitions
function addAnimationStyles() {
    const style = document.createElement('style');
    style.textContent = `
        .animate-in {
            animation: fadeIn 0.8s ease-out forwards;
        }
        
        .fade-in {
            animation: fadeIn 0.8s ease-out forwards;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .pre-generated-chart {
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
            border-radius: 4px;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        
        .pre-generated-chart:hover {
            transform: translateY(-5px);
            box-shadow: 0 6px 12px rgba(0,0,0,0.15);
        }
        
        #roi-meter-fill {
            transition: width 1.5s cubic-bezier(0.19, 1, 0.22, 1), 
                        background-color 1s ease;
        }
        
        .section-title {
            width: 100%;
            text-align: center;
            margin: 40px 0 20px;
            font-size: 24px;
            color: #333;
            position: relative;
        }
        
        .section-title::after {
            content: '';
            position: absolute;
            bottom: -10px;
            left: 50%;
            transform: translateX(-50%);
            width: 100px;
            height: 3px;
            background: linear-gradient(90deg, #3498db, #27ae60);
        }
        
        /* GPU info styling */
        .gpu-info-container {
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
            margin-top: 15px;
        }
        
        .gpu-specs {
            flex: 1;
            min-width: 250px;
            background: linear-gradient(135deg, #76b900 0%, #5a8e00 100%);
            border-radius: 8px;
            padding: 15px;
            color: white;
            box-shadow: 0 4px 8px rgba(0,0,0,0.15);
        }
        
        .gpu-model-name {
            font-size: 18px;
            font-weight: bold;
            margin-bottom: 10px;
            border-bottom: 1px solid rgba(255,255,255,0.3);
            padding-bottom: 5px;
        }
        
        .gpu-specs-details {
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        
        .spec-item {
            display: flex;
            justify-content: space-between;
        }
        
        .gpu-constraint-info {
            flex: 1;
            min-width: 250px;
            background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);
            border-radius: 8px;
            padding: 15px;
            color: white;
            box-shadow: 0 4px 8px rgba(0,0,0,0.15);
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        
        .constraint-item {
            display: flex;
            justify-content: space-between;
            padding: 5px 0;
            border-bottom: 1px solid rgba(255,255,255,0.2);
        }
        
        .constraint-item:last-child {
            border-bottom: none;
        }
    `;
    document.head.appendChild(style);
}

// Initialize everything when the page loads
document.addEventListener('DOMContentLoaded', function() {
    // Add animation styles
    addAnimationStyles();
    
    // Load results with slight delay for visual effect
    setTimeout(() => {
        loadPreCalculatedResults();
        loadChartImages();
    }, 300);
});
