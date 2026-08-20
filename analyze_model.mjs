import onnxProto from 'onnx-proto';
import fs from 'fs';

const { onnx } = onnxProto;

// Simplified analysis of the ONNX model structure
const buffer = fs.readFileSync('public/examples/silero-vad-16k-fixed.onnx');
const model = onnx.ModelProto.decode(buffer);
const graph = model.graph;

console.log('=== ONNX Graph Analysis ===');
console.log('Nodes:', graph.node.length);

// Count operations by type and suffix
const opCounts = {};
const suffixes = new Set();
const nodesByType = {};

for (const node of graph.node) {
  const op = node.opType || 'Unknown';
  opCounts[op] = (opCounts[op] || 0) + 1;
  
  // Extract suffix from first output if present
  const outputName = node.output?.[0] || '';
  const match = outputName.match(/(_\d+)$/);
  if (match) suffixes.add(match[1]);
  
  if (\!nodesByType[op]) nodesByType[op] = [];
  nodesByType[op].push(outputName);
}

console.log('\nOperations by type:');
Object.entries(opCounts).sort((a, b) => b[1] - a[1]).forEach(([op, count]) => {
  console.log(`  ${op}: ${count}`);
});

console.log('\nFrame suffixes found:', Array.from(suffixes).sort());
console.log('\nDuplication analysis:');
const hasFrameDuplication = suffixes.has('_0') && suffixes.has('_1');
console.log('  Frame duplication (_0, _1 suffixes):', hasFrameDuplication);

if (hasFrameDuplication) {
  const countByType = {};
  for (const [op, nodes] of Object.entries(nodesByType)) {
    const suffix0 = nodes.filter(n => n.endsWith('_0')).length;
    const suffix1 = nodes.filter(n => n.endsWith('_1')).length;
    if (suffix0 > 0 || suffix1 > 0) {
      countByType[op] = { _0: suffix0, _1: suffix1 };
    }
  }
  console.log('  Duplicated operations:');
  Object.entries(countByType).forEach(([op, counts]) => {
    if (counts._0 === counts._1) {
      console.log(`    ${op}: ${counts._0} × 2 frames`);
    }
  });
}

// Count initializers (weights)
const initializerCount = graph.initializer.length;
const initializerSize = graph.initializer.reduce((sum, init) => {
  const size = (init.dims || []).reduce((p, d) => p * Number(d), 1);
  return sum + size;
}, 0);

console.log('\nWeights:');
console.log(`  Initializers: ${initializerCount}`);
console.log(`  Total weight elements: ${initializerSize.toLocaleString()}`);

// Estimate if you had 512-frame single model
console.log('\nSize estimation:');
console.log(`  Current (2 frames): ${graph.node.length} nodes`);
const nonDupOps = graph.node.filter(n => \!(n.output?.[0]?.match(/(_\d+)$/))).length;
const dupOpsPerFrame = (graph.node.length - nonDupOps) / 2;
console.log(`  Estimated single frame: ~${Math.ceil(dupOpsPerFrame + nonDupOps)} nodes (~${Math.round((dupOpsPerFrame + nonDupOps) / graph.node.length * 100)}% size)`);

console.log('\nInputs:');
graph.input.forEach(inp => {
  const dims = (inp.type?.tensorType?.shape?.dim || []).map(d => d.dimValue ? Number(d.dimValue) : 1);
  console.log(`  ${inp.name}: [${dims.join(', ')}]`);
});

console.log('\nOutput:');
graph.output.forEach(out => {
  const dims = (out.type?.tensorType?.shape?.dim || []).map(d => d.dimValue ? Number(d.dimValue) : 1);
  console.log(`  ${out.name}: [${dims.join(', ')}]`);
});
