/* 实验注册表：内容里的 data-lab 名字 → 具体实现 */
import { spam, descent, paramcurve, neuron } from './labs-a.js';
import { mlpLab, gptLab, lmLab } from './labs-b.js';
import { compare, cpucost, crossover } from './labs-c.js';
import { attention, sampling, diffusion, matching, pipeline, agentLoop, archLab, loopLab, fullArch } from './labs-d.js';
import { matrixmap, conv } from './labs-e.js';

export const LABS = {
  spam,
  descent,
  paramcurve,
  neuron,
  matrixmap,
  conv,
  mlp: mlpLab,
  gpt: gptLab,
  lm: lmLab,
  compare,
  cpucost,
  crossover,
  attn: attention,
  sample: sampling,
  diffusion,
  match: matching,
  pipeline,
  agent: agentLoop,
  arch: archLab,
  loop: loopLab,
  fullarch: fullArch,
};
