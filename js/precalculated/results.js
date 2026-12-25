
// Pre-calculated results from Python
const preCalculatedResults = {
  "monthly_revenue": 864.0,
  "monthly_costs": {
    "hardware_depreciation": 972.2222222222222,
    "electricity_cost_monthly": 37.8,
    "maintenance_cost": 50,
    "total_monthly_cost": 1060.0222222222221,
    "total_hardware_cost": 35000,
    "gpu_cost": 33500,
    "power_consumption": 700
  },
  "profitability": {
    "monthly_profit": -196.02222222222213,
    "profit_margin": -22.68775720164608,
    "break_even_time_months": null,
    "roi": -20.162285714285705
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
      0.2848256172839506,
      0.1428503086419753,
      0.09552520576131687,
      0.07186265432098765,
      0.05766512345679012,
      0.04820010288065844,
      0.04143937389770723,
      0.036368827160493826,
      0.03242506858710562,
      0.02927006172839506,
      0.026688692480359148,
      0.024537551440329215,
      0.02271735517568851,
      0.02115718694885361,
      0.019805041152263374,
      0.018621913580246913,
      0.017577977487291212,
      0.01665003429355281,
      0.01581976933073424,
      0.01507253086419753,
      0.014396457965902412,
      0.013781846240179573,
      0.013220679012345679,
      0.012706275720164608
    ],
    "break_even_times": [
      36.0,
      36.0,
      36.0,
      36.00000000000001,
      36.0,
      36.0,
      36.0,
      36.0,
      36.00000000000001,
      36.0,
      36.0,
      36.0,
      36.0,
      36.00000000000001,
      36.0,
      36.0,
      36.0,
      36.0,
      36.00000000000001,
      36.0,
      36.0,
      36.0,
      36.0,
      36.00000000000001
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
      -35000,
      -34223.8,
      -33447.600000000006,
      -32671.400000000005,
      -31895.200000000004,
      -31119.000000000004,
      -30342.800000000003,
      -29566.600000000002,
      -28790.4,
      -28014.2,
      -27238.0,
      -26461.8,
      -25685.6,
      -24909.399999999998,
      -24133.199999999997,
      -23356.999999999996,
      -22580.799999999996,
      -21804.599999999995,
      -21028.399999999994,
      -20252.199999999993,
      -19475.999999999993,
      -18699.799999999992,
      -17923.59999999999,
      -17147.39999999999,
      -16371.19999999999,
      -15594.999999999989,
      -14818.799999999988,
      -14042.599999999988,
      -13266.399999999987,
      -12490.199999999986,
      -11713.999999999985,
      -10937.799999999985,
      -10161.599999999984,
      -9385.399999999983,
      -8609.199999999983,
      -7832.999999999983,
      -7056.799999999983,
      -41280.599999999984,
      -40504.39999999999,
      -39728.19999999999,
      -38951.99999999999,
      -38175.799999999996,
      -37399.6,
      -36623.4,
      -35847.200000000004,
      -35071.00000000001,
      -34294.80000000001,
      -33518.60000000001,
      -32742.400000000012,
      -31966.20000000001,
      -31190.00000000001,
      -30413.80000000001,
      -29637.60000000001,
      -28861.40000000001,
      -28085.200000000008,
      -27309.000000000007,
      -26532.800000000007,
      -25756.600000000006,
      -24980.400000000005,
      -24204.200000000004,
      -23428.000000000004
    ],
    "cumulative_cost": [
      35000,
      35087.8,
      35175.600000000006,
      35263.40000000001,
      35351.20000000001,
      35439.000000000015,
      35526.80000000002,
      35614.60000000002,
      35702.40000000002,
      35790.200000000026,
      35878.00000000003,
      35965.80000000003,
      36053.600000000035,
      36141.40000000004,
      36229.20000000004,
      36317.000000000044,
      36404.80000000005,
      36492.60000000005,
      36580.40000000005,
      36668.200000000055,
      36756.00000000006,
      36843.80000000006,
      36931.600000000064,
      37019.40000000007,
      37107.20000000007,
      37195.00000000007,
      37282.800000000076,
      37370.60000000008,
      37458.40000000008,
      37546.200000000084,
      37634.00000000009,
      37721.80000000009,
      37809.60000000009,
      37897.400000000096,
      37985.2000000001,
      38073.0000000001,
      38160.800000000105,
      73248.60000000011,
      73336.40000000011,
      73424.20000000011,
      73512.00000000012,
      73599.80000000012,
      73687.60000000012,
      73775.40000000013,
      73863.20000000013,
      73951.00000000013,
      74038.80000000013,
      74126.60000000014,
      74214.40000000014,
      74302.20000000014,
      74390.00000000015,
      74477.80000000015,
      74565.60000000015,
      74653.40000000015,
      74741.20000000016,
      74829.00000000016,
      74916.80000000016,
      75004.60000000017,
      75092.40000000017,
      75180.20000000017,
      75268.00000000017
    ],
    "cumulative_revenue": [
      0,
      864.0,
      1728.0,
      2592.0,
      3456.0,
      4320.0,
      5184.0,
      6048.0,
      6912.0,
      7776.0,
      8640.0,
      9504.0,
      10368.0,
      11232.0,
      12096.0,
      12960.0,
      13824.0,
      14688.0,
      15552.0,
      16416.0,
      17280.0,
      18144.0,
      19008.0,
      19872.0,
      20736.0,
      21600.0,
      22464.0,
      23328.0,
      24192.0,
      25056.0,
      25920.0,
      26784.0,
      27648.0,
      28512.0,
      29376.0,
      30240.0,
      31104.0,
      31968.0,
      32832.0,
      33696.0,
      34560.0,
      35424.0,
      36288.0,
      37152.0,
      38016.0,
      38880.0,
      39744.0,
      40608.0,
      41472.0,
      42336.0,
      43200.0,
      44064.0,
      44928.0,
      45792.0,
      46656.0,
      47520.0,
      48384.0,
      49248.0,
      50112.0,
      50976.0,
      51840.0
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
    "name": "NVIDIA H100",
    "cost": 33500,
    "memory_gb": 80,
    "power_w": 700
  },
  "constrained_threads": 2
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
    document.getElementById('concurrent-threads').value = 2;
    document.getElementById('llm-size').value = 70;
    document.getElementById('vram-required').value = 40;
    document.getElementById('gpu-cost').value = 33500;
    document.getElementById('cpu-cost').value = 500;
    document.getElementById('ram-cost').value = 300;
    document.getElementById('other-hardware').value = 700;
    document.getElementById('hardware-lifespan').value = 3;
    document.getElementById('electricity-cost').value = 0.15;
    document.getElementById('power-consumption').value = 700;
    document.getElementById('maintenance-cost').value = 50;
    
    // Update ROI calculator UI elements with animated transitions
    document.getElementById('roi-utilization-value').textContent = 12;
    document.getElementById('roi-utilization').value = 12;
    document.getElementById('roi-price-value').textContent = 0.02;
    document.getElementById('roi-price').value = 0.02;
    document.getElementById('roi-threads-value').textContent = 2;
    document.getElementById('roi-threads').value = 2;
    
    const roi = preCalculatedResults.profitability.roi;
    const roiAvailable = Number.isFinite(roi);
    document.getElementById('roi-reading').hidden = !roiAvailable;
    document.getElementById('roi-unavailable').hidden = roiAvailable;
    document.getElementById('roi-breakeven').textContent = 'Never';
    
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
                        <span class="constraint-value">2</span>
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
