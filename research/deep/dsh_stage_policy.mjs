// Apply the task's remaining step budget before the native loop contacts the provider.
export const name = 'researchagent-stage-policy';

export function apply(ctx, { maxSteps }) {
  if (!Number.isSafeInteger(maxSteps) || maxSteps < 1) {
    throw new Error('ResearchAgent stage budget must be a positive integer.');
  }
  ctx.on('agent/pre-step', ({ step }, next) => {
    if (step > maxSteps) {
      return Promise.resolve({ kind: 'reject' });
    }
    return next();
  });
}
