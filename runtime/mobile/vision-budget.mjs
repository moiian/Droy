// Basalt v0.7.3 qwen4exp A3B, fit_size in src/vision/preprocess.cpp.
// Work in merged patch units. nearbyint uses ties-to-even.
const nearest = x => x % 1 === 0.5 ? 2 * Math.round((x - 0.5) / 2) : Math.round(x);
const valid = n => Number.isSafeInteger(n) && n > 0;
export function basaltTokens(width, height) {
  if (!valid(width) || !valid(height)) return 16384;
  let w = nearest(width / 32), h = nearest(height / 32);
  if (w * h > 16384) {
    const scale = Math.sqrt(height * width / (16384 * 1024));
    w = Math.floor(width / scale / 32);
    h = Math.floor(height / scale / 32);
  } else if (w * h < 64) {
    const scale = Math.sqrt(64 * 1024 / (height * width));
    w = Math.ceil(width * scale / 32);
    h = Math.ceil(height * scale / 32);
  }
  // Only a single-axis clamp can exceed the maximum after flooring.
  return Math.min(16384, Math.max(1, w) * Math.max(1, h));
}

export function imagePolicy(profile, model) {
  const mode = profile.droyVision.get(model);
  const limit = mode === 'basalt-daily' ? 699392 : mode === 'basalt-detail' ? 1572864 : Infinity;
  return { maxPixels: Math.min(profile.requestImagePixelBudget, limit), maxBytes: profile.requestImageMaxBytes };
}

export function basaltPricing(policy, target, handle, omitted) {
  return { source: 'basalt', priceImages: images => images.map(({attachment: ref, offloaded}) => {
    if (offloaded) return { visualTokens: 0, text: omitted(ref) };
    if (!valid(ref?.width) || !valid(ref?.height)) return { visualTokens: 16384, text: '' };
    const size = target(ref, policy);
    // Mirror boundedPng's fit and integer rounding. If the byte limit can
    // force further resizes, bound all possible 0.75 steps without decoding.
    const ratio = Math.min(1, size.width / ref.width, size.height / ref.height);
    let width = Math.max(1, Math.floor(ref.width * ratio)), height = Math.max(1, Math.floor(ref.height * ratio));
    const text = handle(ref, {width, height});
    let visualTokens = basaltTokens(width, height);
    while (Math.max(width,height) > 1 && width * height * 5 + 1024 > policy.maxBytes) {
      width = Math.max(1, Math.floor(width * 0.75));
      height = Math.max(1, Math.floor(height * 0.75));
      visualTokens = Math.max(visualTokens, basaltTokens(width, height));
    }
    return { visualTokens, text, targetWidth:size.width, targetHeight:size.height };
  }) };
}
