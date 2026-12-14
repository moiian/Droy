// Applied to the hash-locked pi-ai adapter after the privacy patch.
export function patchVision(source) {
  function replace(from, to) {
    if (source.split(from).length !== 2) throw Error('Unexpected pi-ai vision anchor: ' + from);
    source = source.replace(from, to);
  }
  replace('const modelFields = {', 'const modelFields = {\n\tdroyVision: z.union(["basalt-daily", "basalt-detail"]),');
  replace('configuredMaxTokens: catalog?.configuredMaxTokens', `droyVision: new Map([
        ...Object.entries(source.modelOverrides ?? {}),
        ...(source.models ?? []).map(entry => [entry.id, entry])
      ].filter(([, entry]) => entry.droyVision).map(([id, entry]) => [id, entry.droyVision])),
      configuredMaxTokens: catalog?.configuredMaxTokens`);
  replace('imageRequestTarget(provider, model, image) {', `imageRequestPricing(provider, model) {
    const profile = this.current().profiles.get(provider);
    if (!profile?.droyVision.has(model)) return undefined;
    return basaltPricing(imagePolicy(profile, model), requestImageTarget, requestImageHandleText, offloadedImageText);
  }
  imageRequestTarget(provider, model, image) {`);
  replace('maxPixels: profile.requestImagePixelBudget,\n\t\t\tmaxBytes: profile.requestImageMaxBytes',
    '...imagePolicy(profile, model)');
  replace('maxPixels: profile.requestImagePixelBudget,\n\t\t\t\t\t\tmaxBytes: profile.requestImageMaxBytes',
    '...imagePolicy(profile, options.model)');
  return 'import { basaltPricing, imagePolicy } from "@droyagent/mobile/vision-budget";\n' + source;
}
