import assert from 'node:assert/strict';
import test from 'node:test';
import { calculateAll, calculateProfitability } from '../js/calculator.js';
import { formatRoi } from '../js/charts.js';
import { createHeatmap, generateHeatmapData } from '../js/heatmap.js';

const scenario = {
    chargePerMinute: 0.1,
    dailyUtilization: 1,
    concurrentThreads: 1,
    gpuCost: 0,
    cpuCost: 0,
    ramCost: 0,
    otherHardwareCost: 0,
    hardwareLifespan: 1,
    electricityCost: 0,
    powerConsumption: 0,
    maintenanceCost: 30
};

test('zero purchase cost leaves profitability and payback available but has no ROI', () => {
    const profitable = calculateAll(scenario).profitability;
    assert.equal(profitable.monthlyProfit, 150);
    assert.equal(profitable.breakEvenTimeMonths, 0);
    assert.equal(profitable.roi, null);

    for (const revenue of [20, 30]) {
        const result = calculateProfitability(revenue, 30, 0, 1);
        assert.equal(result.monthlyProfit, revenue - 30);
        assert.equal(result.breakEvenTimeMonths, Infinity);
        assert.equal(result.roi, null);
    }
});

test('positive purchase cost retains the percentage and uses cash-flow payback', () => {
    const result = calculateAll({ ...scenario, gpuCost: 300 }).profitability;
    assert.equal(result.monthlyProfit, 125);
    assert.equal(result.breakEvenTimeMonths, 2);
    assert.equal(result.roi, 500);
    assert.equal(formatRoi(result.roi), '500.00%');
    assert.equal(formatRoi(calculateProfitability(30, 30, 300, 1).roi), '0.00%');
});

test('payback and cumulative profit use cash flow without double-counting hardware', () => {
    const result = calculateAll({
        chargePerMinute: 200 / (12 * 60 * 30),
        dailyUtilization: 12,
        concurrentThreads: 1,
        gpuCost: 1200,
        cpuCost: 0,
        ramCost: 0,
        otherHardwareCost: 0,
        hardwareLifespan: 1,
        electricityCost: 0,
        powerConsumption: 0,
        maintenanceCost: 0
    });

    assert.ok(Math.abs(result.profitability.breakEvenTimeMonths - 6) < 1e-8);
    assert.ok(Math.abs(result.profitability.roi - 100) < 1e-8);
    assert.ok(Math.abs(result.profitOverTime.cumulativeProfit[0] + 1200) < 1e-8);
    assert.ok(Math.abs(result.profitOverTime.cumulativeProfit[1] + 1000) < 1e-8);
    assert.ok(Math.abs(result.profitOverTime.cumulativeProfit[6]) < 1e-8);
    assert.ok(Math.abs(result.profitOverTime.cumulativeProfit[12] - 1200) < 1e-8);
});

test('payback is unavailable when recovery takes longer than one hardware lifespan', () => {
    const withinLifespan = calculateProfitability(100, 0, 1200, 1, 0);
    const beyondLifespan = calculateProfitability(100, 0, 1800, 1, 0);

    assert.equal(withinLifespan.breakEvenTimeMonths, 12);
    assert.equal(beyondLifespan.breakEvenTimeMonths, Infinity);
});

test('price frontier reuses shared cash-flow payback for feasible capacity', () => {
    const result = calculateAll({
        chargePerMinute: 0.02,
        dailyUtilization: 12,
        concurrentThreads: 2,
        gpuCost: 33500,
        cpuCost: 500,
        ramCost: 300,
        otherHardwareCost: 700,
        hardwareLifespan: 3,
        electricityCost: 0.15,
        powerConsumption: 700,
        maintenanceCost: 50
    });

    assert.equal(result.priceFrontier.minPrices.length, 24);
    assert.ok(result.priceFrontier.minPrices.every(price => Number.isFinite(price)));
    for (const months of result.priceFrontier.breakEvenTimes) {
        assert.ok(Math.abs(months - 36) < 1e-6);
    }

    const index = 11;
    const minPrice = result.priceFrontier.minPrices[index];
    const revenue = minPrice * 12 * 60 * 30 * 2;
    const operatingCost = result.monthlyCosts.electricityCostMonthly + 50;
    const summary = calculateProfitability(
        revenue,
        result.monthlyCosts.totalMonthlyCost,
        result.hardwareCost,
        3,
        operatingCost
    );
    assert.ok(
        Math.abs(result.priceFrontier.breakEvenTimes[index] - summary.breakEvenTimeMonths) < 1e-9
    );
});

test('price frontier reports unavailable payback when no thread fits', () => {
    const result = calculateAll({
        chargePerMinute: 0.02,
        dailyUtilization: 12,
        concurrentThreads: 0,
        gpuCost: 33500,
        cpuCost: 500,
        ramCost: 300,
        otherHardwareCost: 700,
        hardwareLifespan: 3,
        electricityCost: 0.15,
        powerConsumption: 700,
        maintenanceCost: 50
    });

    assert.ok(result.priceFrontier.minPrices.every(price => price === null));
    assert.ok(result.priceFrontier.breakEvenTimes.every(months => months === Infinity));
});

test('zero-cost heatmap points keep their profit and display ROI as unavailable', () => {
    const { data } = generateHeatmapData(scenario, 'utilization', 'price');
    assert.ok(data.length > 0);
    for (const point of data) {
        assert.ok(Number.isFinite(point.profit));
        assert.equal(point.roi, null);
        assert.equal(formatRoi(point.roi), 'Unavailable');
    }
});

test('heatmap radius callbacks work when called with a context and no receiver', (t) => {
    globalThis.document = { getElementById: () => ({ getContext: () => ({}) }) };
    globalThis.Chart = class {
        constructor(_context, config) {
            this.config = config;
        }
    };
    t.after(() => {
        delete globalThis.document;
        delete globalThis.Chart;
    });

    const heatmap = createHeatmap('test-heatmap', generateHeatmapData(scenario, 'utilization', 'price'));
    const { pointRadius, pointHoverRadius } = heatmap.config.data.datasets[0];
    const context = { chart: { height: 240 } };
    assert.equal(pointHoverRadius(context), pointRadius(context) * 1.2);
});

test('heatmap uses valid break-even colors when all profits are zero', (t) => {
    globalThis.document = { getElementById: () => ({ getContext: () => ({}) }) };
    globalThis.Chart = class {
        constructor(_context, config) {
            this.config = config;
        }
    };
    t.after(() => {
        delete globalThis.document;
        delete globalThis.Chart;
    });

    const breakEven = { ...scenario, chargePerMinute: 0, maintenanceCost: 0 };
    const grid = generateHeatmapData(breakEven, 'utilization', 'threads');
    assert.ok(grid.data.length > 0);
    const heatmap = createHeatmap('break-even-heatmap', grid);
    for (const dataset of heatmap.config.data.datasets) {
        dataset.data.forEach((point, dataIndex) => {
            assert.equal(point.profit, 0);
            const color = dataset.pointBackgroundColor({ dataset, dataIndex });
            assert.equal(color, 'rgba(100, 200, 100, 0.8)');
        });
    }
});

test('form calculations preserve the last valid result and read scientific notation', async (t) => {
    const inputs = {
        'charge-per-minute': 0.02,
        'utilization-rate': 24,
        'concurrent-threads': 4,
        'llm-size': 70,
        'vram-required': 40,
        'gpu-cost': 3000,
        'cpu-cost': 500,
        'ram-cost': 300,
        'other-hardware': 700,
        'hardware-lifespan': 3,
        'electricity-cost': 0.15,
        'power-consumption': 800,
        'maintenance-cost': 50
    };
    const elements = new Map();
    function getElementById(id) {
        if (!elements.has(id)) {
            const value = inputs[id];
            elements.set(id, {
                value: String(value ?? 1),
                valueAsNumber: value,
                validity: {},
                labels: [{ textContent: id }],
                validationMessage: 'Use the allowed range.',
                textContent: '',
                style: {},
                classList: { add() {}, remove() {} },
                getContext: () => ({}),
                addEventListener(name, listener) { this[name] = listener; },
                setAttribute(name, attributeValue) { this[name] = attributeValue; }
            });
        }
        return elements.get(id);
    }
    globalThis.document = { readyState: 'loading', addEventListener() {}, getElementById };
    globalThis.Chart = class { destroy() {} };
    t.after(() => {
        delete globalThis.document;
        delete globalThis.Chart;
    });

    const { calculateAndDisplayResults } = await import('../js/main.js');
    const revenue = getElementById('monthly-revenue');
    const status = getElementById('input-validation-status');
    const utilization = getElementById('utilization-rate');
    const threads = getElementById('concurrent-threads');
    calculateAndDisplayResults();
    assert.equal(revenue.textContent, '$3456.00');
    assert.equal(status.textContent, '');

    Object.assign(utilization, { value: '30', valueAsNumber: 30, validity: { rangeOverflow: true } });
    calculateAndDisplayResults();
    assert.equal(revenue.textContent, '$3456.00');
    assert.equal(utilization['aria-invalid'], 'true');
    assert.match(status.textContent, /utilization-rate.*allowed range/);

    Object.assign(utilization, { value: '', valueAsNumber: NaN, validity: {} });
    calculateAndDisplayResults();
    assert.equal(revenue.textContent, '$3456.00');
    assert.match(status.textContent, /Enter a number/);

    const { initRoiCalculator } = await import('../js/roi-calculator.js');
    let roiBaseParams = null;
    initRoiCalculator(() => roiBaseParams);
    const roiSlider = getElementById('roi-utilization');
    assert.equal(typeof roiSlider.input, 'function');

    Object.assign(utilization, { value: '24', valueAsNumber: 24 });
    Object.assign(threads, { value: '1.5', valueAsNumber: 1.5 });
    calculateAndDisplayResults();
    assert.equal(revenue.textContent, '$3456.00');
    assert.match(status.textContent, /concurrent-threads.*whole number/);

    Object.assign(threads, { value: '1e2', valueAsNumber: 100 });
    calculateAndDisplayResults();
    assert.equal(revenue.textContent, '$86400.00');
    assert.equal(threads['aria-invalid'], 'false');
    assert.equal(status.textContent, '');

    roiBaseParams = { ...scenario, gpuCost: 1200 };
    const roiValue = getElementById('roi-value');
    roiValue.textContent = 'pending';
    roiSlider.value = '4';
    roiSlider.input();
    assert.equal(getElementById('roi-utilization-value').textContent, '4');
    assert.ok(Number.isFinite(Number(roiValue.textContent)));
});
