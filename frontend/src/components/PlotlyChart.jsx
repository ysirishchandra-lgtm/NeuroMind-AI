import createPlotlyComponent from 'react-plotly.js/factory';
import Plotly from 'plotly.js-dist-min';

const Plot = createPlotlyComponent(Plotly);

const BASE_DARK_LAYOUT = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(10, 16, 32, 0.55)',
  font: {
    color: '#cbd5e1',
    family: 'Inter, system-ui, -apple-system, sans-serif',
    size: 12,
  },
  xaxis: {
    gridcolor: 'rgba(148, 163, 184, 0.1)',
    zerolinecolor: 'rgba(148, 163, 184, 0.18)',
  },
  yaxis: {
    gridcolor: 'rgba(148, 163, 184, 0.1)',
    zerolinecolor: 'rgba(148, 163, 184, 0.18)',
  },
  margin: { t: 44, r: 22, b: 54, l: 58 },
  autosize: true,
};

export function PlotlyChart({ data, layout = {}, config = {}, style = {} }) {
  const mergedLayout = {
    ...BASE_DARK_LAYOUT,
    ...layout,
    font: {
      ...BASE_DARK_LAYOUT.font,
      ...(layout.font || {}),
    },
    xaxis: {
      ...BASE_DARK_LAYOUT.xaxis,
      ...(layout.xaxis || {}),
    },
    yaxis: {
      ...BASE_DARK_LAYOUT.yaxis,
      ...(layout.yaxis || {}),
    },
    margin: {
      ...BASE_DARK_LAYOUT.margin,
      ...(layout.margin || {}),
    },
  };

  return (
    <Plot
      data={data}
      layout={mergedLayout}
      config={{ responsive: true, displayModeBar: false, ...config }}
      useResizeHandler
      style={{ width: '100%', height: '100%', ...style }}
    />
  );
}
