import React from 'react';

const AnalysisPage: React.FC = () => (
  <section>
    <h2 className="text-2xl font-bold mb-6 text-green-700">Analysis</h2>
    <div className="bg-white rounded shadow p-6 mb-6">
      <h3 className="font-semibold mb-4">Typing Speed Over Time</h3>
      {/* Placeholder for chart */}
      <div className="w-full h-48 bg-gray-100 flex items-center justify-center rounded">
        <span className="text-gray-400">[Chart Placeholder]</span>
      </div>
    </div>
    <div className="bg-white rounded shadow p-6">
      <h3 className="font-semibold mb-2">Insights</h3>
      <ul className="list-disc pl-5 text-gray-600">
        <li>Your speed is improving steadily.</li>
        <li>Accuracy remains consistently high.</li>
        <li>Consider practicing with longer texts for further improvement.</li>
      </ul>
    </div>
  </section>
);

export default AnalysisPage;
