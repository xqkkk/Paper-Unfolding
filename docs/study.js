const examples = [
  ["Inferred request","The generator reads the title and summaries of every section to infer what paper an author might set out to write.","Write a paper comparing two training algorithms. Explain how you measured speed and whether the faster method preserved accuracy."],
  ["Inferred plan","The request and summaries give the generator a view of the whole paper. Its plan includes an outline of every section.","Introduce the bottleneck. Describe the two algorithms and the shared setup. Compare training times, then check accuracy."],
  ["Inferred context","The generator sees the methods section and summaries of the other sections. It explains which details matter for interpreting the results.","Readers will want to know whether the speedup comes from the algorithm or the hardware. I should specify the GPU and batch size for both runs."],
  ["Original section","The cleaned section follows its deliberation verbatim. The sequence repeats this pair for each subsequent section.","We ran both algorithms on one GPU with a batch size of 64. For each algorithm, we recorded the time needed to reach 90% validation accuracy."],
  ["Inferred review","The generator uses section summaries and the original abstract to reconstruct the choice of findings for the abstract.","The key comparison is time to reach the same accuracy. Include both times and the hardware condition so the reader can interpret the speedup."],
  ["Original abstract","The abstract closes the sequence. The student has now seen the plan, each deliberation, every section and the review.","On a single GPU, our method reached 90% validation accuracy in 30 minutes, compared with 45 minutes for the baseline."]
];
const $ = id => document.getElementById(id);
const stages = document.querySelectorAll('[data-step]');
stages.forEach((b,i)=>b.addEventListener('click',()=>{
  stages.forEach((a,j)=>a.setAttribute('aria-pressed',String(i===j)));
  ['origin','explain','sample'].forEach((id,j)=>$(id).textContent=examples[i][j]);
}));

$('copybtn').addEventListener('click',async()=>{
  const label=$('copybtn').querySelector('span');
  try {
    await navigator.clipboard.writeText($('citation').textContent);
    label.textContent='Copied';
  } catch {
    const range=document.createRange();range.selectNodeContents($('citation'));
    const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);
    label.textContent='Selected for copying';
  }
  setTimeout(()=>label.textContent='Copy BibTeX',2400);
});
