import assert from 'node:assert/strict';
import test from 'node:test';
import { calculateAll, calculateProfitability } from '../js/calculator.js';
import { formatRoi } from '../js/charts.js';
import { generateHeatmapData } from '../js/heatmap.js';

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

test('positive purchase cost retains the percentage and original payback', () => {
    const result = calculateAll({ ...scenario, gpuCost: 300 }).profitability;
    assert.equal(result.monthlyProfit, 125);
    assert.equal(result.breakEvenTimeMonths, 2.4);
    assert.equal(result.roi, 500);
    assert.equal(formatRoi(result.roi), '500.00%');
    assert.equal(formatRoi(calculateProfitability(30, 30, 300, 1).roi), '0.00%');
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
