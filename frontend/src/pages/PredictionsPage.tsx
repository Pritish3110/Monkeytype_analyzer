import React from 'react';

const predictions = [
  { label: 'Next Session Speed (WPM)', value: 72 },
  { label: 'Expected Accuracy (%)', value: 98 },
  { label: 'Improvement (%)', value: '+3%' },
];

const PredictionsPage: React.FC = () => (
  <section>
    <h2 className="text-2xl font-bold mb-6 text-purple-700">Predictions</h2>
    <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 mb-8">
      {predictions.map(pred => (
        <div key={pred.label} className="bg-white shadow rounded p-6 text-center">
          <div className="text-3xl font-bold text-purple-600">{pred.value}</div>
          <div className="text-gray-500 mt-2">{pred.label}</div>
        </div>
      ))}
    </div>
    <div className="bg-white rounded shadow p-6">
      <h3 className="font-semibold mb-2">How predictions are made</h3>
      <p className="text-gray-600">
        Predictions are based on your recent typing sessions and improvement trends. Keep practicing to get more accurate forecasts!
      </p>
    </div>
  </section>
);

export default PredictionsPage;
