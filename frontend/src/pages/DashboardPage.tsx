import React from 'react';

const stats = [
  { label: 'Total Sessions', value: 42 },
  { label: 'Average Speed (WPM)', value: 68 },
  { label: 'Accuracy (%)', value: 97 },
];

const DashboardPage: React.FC = () => (
  <section>
    <h2 className="text-2xl font-bold mb-6 text-blue-700">Dashboard</h2>
    <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 mb-8">
      {stats.map(stat => (
        <div key={stat.label} className="bg-white shadow rounded p-6 text-center">
          <div className="text-3xl font-bold text-blue-600">{stat.value}</div>
          <div className="text-gray-500 mt-2">{stat.label}</div>
        </div>
      ))}
    </div>
    <div className="bg-white rounded shadow p-6">
      <h3 className="font-semibold mb-2">Recent Activity</h3>
      <ul className="list-disc pl-5 text-gray-600">
        <li>Session on 2024-06-01: 70 WPM, 98% accuracy</li>
        <li>Session on 2024-05-28: 65 WPM, 96% accuracy</li>
        <li>Session on 2024-05-25: 69 WPM, 97% accuracy</li>
      </ul>
    </div>
  </section>
);

export default DashboardPage;
