export function buildConfusionMatrixChart(matrix, classNames, title) {
  const annotations = [];
  for (let row = 0; row < matrix.length; row += 1) {
    for (let col = 0; col < matrix[row].length; col += 1) {
      const val = matrix[row][col];
      annotations.push({
        x: classNames[col],
        y: classNames[row],
        text: String(val),
        showarrow: false,
        font: {
          color: val > 0 ? '#f8fafc' : '#64748b',
          size: 13,
          weight: 'bold',
        },
      });
    }
  }

  return {
    data: [
      {
        type: 'heatmap',
        z: matrix,
        x: classNames,
        y: classNames,
        colorscale: [
          [0, '#0f172a'],
          [0.35, '#164e63'],
          [0.7, '#0284c7'],
          [1, '#22d3ee'],
        ],
        showscale: false,
        hovertemplate: 'Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>',
      },
    ],
    layout: {
      title: { text: title, font: { size: 13, color: '#f1f5f9' } },
      xaxis: {
        title: { text: 'Predicted Class', font: { size: 11, color: '#94a3b8' } },
        gridcolor: 'rgba(148,163,184,0.08)',
      },
      yaxis: {
        title: { text: 'Actual Class', font: { size: 11, color: '#94a3b8' } },
        autorange: 'reversed',
        gridcolor: 'rgba(148,163,184,0.08)',
      },
      annotations,
      margin: { t: 46, r: 20, b: 62, l: 88 },
      height: 315,
    },
  };
}
