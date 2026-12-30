"use strict";

const liveDemos = [
  {
    file: "./assets/videos/01_target_redirection_selective_gating.mp4",
    title: "Speculative Reasoning & Selective Target Redirection",
    badges: [
      { text: "Core Mechanism #1", tone: "blue" },
      { text: "CTSA Learned Gating", tone: "teal" },
      { text: "LIBERO-Pro · Spatial (Task)", tone: "neutral" },
    ],
    caption:
      "<strong>Speculative reasoning with near-zero control wait.</strong> While native π<sub>0.5</sub> executes continuously without pausing, Qwen3.5-9B computes a spatial anchor asynchronously in <strong>1.52 s</strong> (<strong>0.013 ms</strong> control wait). At step 15 the anchor arrives and native execution continues; at step 25 CTSA <strong>rejects</strong> premature intervention (Utility −0.44); at step 30 CTSA <strong>approves</strong> Target Redirection (Utility +0.79), steering the gripper to the target bowl before returning control to π<sub>0.5</sub> to succeed in <strong>135 steps (7.58 s)</strong>, while Direct π<sub>0.5</sub> fails at 220 steps.",
    metrics: [
      { label: "Async VLM Latency", value: "1.52 s (Qwen3.5-9B)", tone: "blue" },
      { label: "Control-Loop Wait", value: "0.013 ms (Non-blocking)", tone: "teal" },
      { label: "CTSA Decisions", value: "t=25 Reject → t=30 Accept", tone: "teal" },
      { label: "Outcome", value: "S²Ctrl 7.58 s ✓ vs Direct ✗", tone: "blue" },
    ],
  },
  {
    file: "./assets/videos/02_destination_redirection_geometric.mp4",
    title: "Geometric Destination Redirection",
    badges: [
      { text: "Core Mechanism #2", tone: "blue" },
      { text: "Geometric Rule Trigger", tone: "teal" },
      { text: "LIBERO-Pro · Spatial (Position)", tone: "neutral" },
    ],
    caption:
      "<strong>Reversing transport drift without blocking control.</strong> Direct π<sub>0.5</sub> grasps the correct bowl on the stove but carries it toward the wrong container and fails. With S<sup>2</sup>Ctrl (Qwen3.8-27B, <strong>3.46 s</strong> VLM inference, <strong>0.037 ms</strong> control wait), a deterministic geometric heading check detects a <strong>169.3° &gt; 65°</strong> transport divergence at step 110, triggers Destination Redirection, and safely places the bowl on the target plate in <strong>162 steps (10.40 s)</strong>.",
    metrics: [
      { label: "Async VLM Latency", value: "3.46 s (Qwen3.8-27B)", tone: "blue" },
      { label: "Control-Loop Wait", value: "0.037 ms (Non-blocking)", tone: "teal" },
      { label: "Trigger Signal", value: "Heading 169.3° > 65° @ t=110", tone: "teal" },
      { label: "Outcome", value: "S²Ctrl 10.40 s ✓ vs Direct ✗", tone: "blue" },
    ],
  },
  {
    file: "./assets/videos/03_selectivity_zero_intervention.mp4",
    title: "Selectivity: Knowing When Not to Intervene",
    badges: [
      { text: "Core Mechanism #3", tone: "blue" },
      { text: "CTSA Zero-Harm Preserve", tone: "teal" },
      { text: "LIBERO-Pro · Object (Position)", tone: "neutral" },
    ],
    caption:
      "<strong>Zero unnecessary intervention when native π<sub>0.5</sub> is already on track.</strong> On a LIBERO-Object task that Direct π<sub>0.5</sub> solves on its own, S<sup>2</sup>Ctrl (Qwen3.5-9B) completes speculative grounding in <strong>1.55 s</strong> (<strong>0.014 ms</strong> control wait), and CTSA <strong>rejects all 4 candidate interventions</strong> across the trajectory (latest Utility −0.89 at step 70). S<sup>2</sup>Ctrl remains completely non-intrusive and succeeds cleanly with zero harm.",
    metrics: [
      { label: "Async VLM Latency", value: "1.55 s (Qwen3.5-9B)", tone: "blue" },
      { label: "Control-Loop Wait", value: "0.014 ms (Non-blocking)", tone: "teal" },
      { label: "CTSA Decisions", value: "Rejected ×4 · 0 Interventions", tone: "teal" },
      { label: "Outcome", value: "Both Succeed ✓ (Zero Harm)", tone: "teal" },
    ],
  },
  {
    file: "./assets/videos/04_threeway_latency_advantage_9b.mp4",
    title: "Asynchronous Trade-off A: Latency Advantage (9B vs. 27B vs. Direct)",
    badges: [
      { text: "3-Way Trade-off A", tone: "blue" },
      { text: "Latency Advantage (9B > 27B)", tone: "teal" },
      { text: "LIBERO-Pro · Spatial (Task)", tone: "neutral" },
    ],
    caption:
      "<strong>Faster asynchronous grounding unlocks early correction windows.</strong> Under identical 1× real-time execution, both S<sup>2</sup>Ctrl (Qwen3.8-27B) and S<sup>2</sup>Ctrl (Qwen3.5-9B) approve Target Redirection. Because Qwen3.5-9B delivers its anchor twice as fast (<strong>1.52 s @ step 15</strong> vs. <strong>3.38 s @ step 30</strong>), it intervenes earlier and completes placement in <strong>135 steps (7.58 s)</strong>, whereas Qwen3.8-27B runs out of budget right at the plate rim (220 steps) and Direct π<sub>0.5</sub> fails.",
    metrics: [
      { label: "Qwen3.5-9B Arrival", value: "1.52 s @ step 15 → ✓ 7.58 s", tone: "teal" },
      { label: "Qwen3.8-27B Arrival", value: "3.38 s @ step 30 → Timeout", tone: "blue" },
      { label: "Direct π₀.₅", value: "Fails at 220-step cap", tone: "neutral" },
      { label: "Key Insight", value: "Early arrival beats raw scale", tone: "teal" },
    ],
  },
  {
    file: "./assets/videos/05_threeway_grounding_advantage_27b.mp4",
    title: "Asynchronous Trade-off B: Grounding Precision (27B vs. 9B vs. Direct)",
    badges: [
      { text: "3-Way Trade-off B", tone: "blue" },
      { text: "Grounding Precision (27B > 9B)", tone: "coral" },
      { text: "LIBERO-Pro · Goal (Position)", tone: "neutral" },
    ],
    caption:
      "<strong>Higher VLM capacity prevents grounding failures on ambiguous geometry.</strong> On a LIBERO-Goal scene (<em>“Put the wine bottle on the top of the drawer”</em>), Qwen3.5-9B arrives twice as fast (<strong>1.68 s @ step 16</strong>) but predicts an oversized destination box spanning the adjacent wooden rack, leading to failure at 300 steps. Qwen3.8-27B (<strong>3.47 s @ step 31</strong>) tightly localizes the flat drawer top and succeeds cleanly in <strong>110 steps (7.22 s)</strong>, while Direct π<sub>0.5</sub> fails.",
    metrics: [
      { label: "Qwen3.8-27B Arrival", value: "3.47 s @ step 31 → ✓ 7.22 s", tone: "teal" },
      { label: "Qwen3.5-9B Arrival", value: "1.68 s @ step 16 → Box spill", tone: "blue" },
      { label: "Direct π₀.₅", value: "Fails at 300-step cap", tone: "neutral" },
      { label: "Key Insight", value: "Capacity resolves tight scenes", tone: "blue" },
    ],
  },
];

const mainPerturbBars = [
  { label: "Position", direct: 42.85, s2: 50.65, delta: "+7.80", accent: true },
  { label: "Task", direct: 47.15, s2: 53.65, delta: "+6.50", accent: true },
  { label: "Object", direct: 73.85, s2: 72.60, delta: "−1.25", accent: false },
  { label: "Language", direct: 86.15, s2: 86.35, delta: "+0.20", accent: false },
  { label: "4-Perturb", direct: 62.50, s2: 65.81, delta: "+3.31", accent: true },
  { label: "Standard", direct: 88.55, s2: 88.30, delta: "−0.25", accent: false },
];

const mainSuiteBars = [
  { label: "Spatial", direct: 70.00, s2: 76.35, delta: "+6.35", accent: true },
  { label: "Object", direct: 78.10, s2: 76.90, delta: "−1.20", accent: false },
  { label: "Goal", direct: 56.20, s2: 63.95, delta: "+7.75", accent: true },
  { label: "Long", direct: 45.70, s2: 46.05, delta: "+0.35", accent: false },
  { label: "4-Suite Mean", direct: 62.50, s2: 65.81, delta: "+3.31", accent: true },
];

let activeBenchmark = "main";
let activeMainSubtab = "perturbation";
let activeDemoIndex = 0;

function renderPairedBars(rows) {
  return rows
    .map(
      (r) => `
      <div class="twin-row${r.accent ? " accent" : ""}">
        <span>${r.label}</span>
        <div class="twin-bars">
          <i style="width:${r.direct.toFixed(2)}%"><b>${r.direct.toFixed(2)}%</b></i>
          <i class="s2" style="width:${r.s2.toFixed(2)}%"><b>${r.s2.toFixed(2)}% (${r.delta})</b></i>
        </div>
      </div>`
    )
    .join("");
}

function mainMarkup() {
  const isPerturb = activeMainSubtab === "perturbation";
  const subtabs = `
    <div class="subtabs" aria-label="Main result breakdown">
      <button type="button" data-main-sub="perturbation" class="${isPerturb ? "active" : ""}">By Perturbation</button>
      <button type="button" data-main-sub="suite" class="${!isPerturb ? "active" : ""}">By Task Suite</button>
    </div>`;

  const tableHtml = isPerturb
    ? `
      <table>
        <thead>
          <tr><th>Policy</th><th>Pos.</th><th>Task</th><th>Obj.</th><th>Lang.</th><th>Mean</th></tr>
        </thead>
        <tbody>
          <tr class="group-row"><td colspan="6">Published references (original protocols)</td></tr>
          <tr><th>OpenVLA</th><td>0.00</td><td>0.00</td><td>93.00</td><td>97.25</td><td>47.56</td></tr>
          <tr><th>π<sub>0.5</sub></th><td>20.75</td><td>0.75</td><td>96.00</td><td>95.75</td><td>53.31</td></tr>
          <tr><th>OpenWAM-α</th><td>26.10</td><td>25.25</td><td>84.45</td><td>95.95</td><td>57.94</td></tr>
          <tr class="group-row"><td colspan="6">Paired evaluation (8,000 pairs, ours)</td></tr>
          <tr><th>Direct (RLinf π<sub>0.5</sub>)</th><td>42.85</td><td>47.15</td><td>73.85</td><td>86.15</td><td>62.50</td></tr>
          <tr class="highlight"><th>S<sup>2</sup>Ctrl</th><td>50.65</td><td>53.65</td><td>72.60</td><td>86.35</td><td>65.81</td></tr>
          <tr><th>Δ (pp)</th><td class="gain-pos">+7.80</td><td class="gain-pos">+6.50</td><td class="gain-neg">−1.25</td><td>+0.20</td><td class="gain-pos">+3.31</td></tr>
        </tbody>
      </table>`
    : `
      <table>
        <thead>
          <tr><th>Policy</th><th>Spatial</th><th>Object</th><th>Goal</th><th>Long</th><th>Mean</th></tr>
        </thead>
        <tbody>
          <tr class="group-row"><td colspan="6">Published references (original protocols)</td></tr>
          <tr><th>Qwen3.8-27B</th><td>0.4</td><td>2.1</td><td>3.4</td><td>0.3</td><td>1.6</td></tr>
          <tr><th>PEAR</th><td>77.5</td><td>82.7</td><td>46.9</td><td>40.1</td><td>61.8</td></tr>
          <tr><th>PEAR-Go</th><td>72.7</td><td>83.0</td><td>57.3</td><td>40.2</td><td>63.3</td></tr>
          <tr class="group-row"><td colspan="6">Paired evaluation (8,000 pairs, ours)</td></tr>
          <tr><th>Direct (RLinf π<sub>0.5</sub>)</th><td>70.00</td><td>78.10</td><td>56.20</td><td>45.70</td><td>62.50</td></tr>
          <tr class="highlight"><th>S<sup>2</sup>Ctrl</th><td>76.35</td><td>76.90</td><td>63.95</td><td>46.05</td><td>65.81</td></tr>
          <tr><th>Δ (pp)</th><td class="gain-pos">+6.35</td><td class="gain-neg">−1.20</td><td class="gain-pos">+7.75</td><td>+0.35</td><td class="gain-pos">+3.31</td></tr>
        </tbody>
      </table>`;

  return `
    <div class="result-panel" role="tabpanel">
      <div class="panel-intro">
        <div>
          <span class="panel-kicker">40 tasks · 50 reset states · 10,000 paired episodes</span>
          <h3>LIBERO &amp; LIBERO-Pro paired evaluation</h3>
          <p>
            Every pair shares identical initial simulator states and deterministic flow-matching noise. On Position and
            Task perturbations (4,000 pairs), S<sup>2</sup>Ctrl outperforms Direct in <strong>all 50/50</strong> matched
            reset cohorts while intervening in only <strong>6.96%</strong> of all episodes.
          </p>
        </div>
        <div class="big-number">
          <strong>+7.15 pp</strong>
          <span>Position + Task (p = 5.14×10⁻⁴³)</span>
        </div>
      </div>
      ${subtabs}
      <div class="split-results">
        <div class="paired-bars">
          <div class="chart-legend">
            <span>Direct (π₀.₅)</span>
            <span class="legend-s2">S²Ctrl</span>
          </div>
          ${renderPairedBars(isPerturb ? mainPerturbBars : mainSuiteBars)}
        </div>
        <div class="table-wrap">${tableHtml}</div>
      </div>
      <div class="summary-strip-4">
        <div class="summary-card accent">
          <span>Position + Task (4,000)</span>
          <strong>52.15%</strong>
          <small>+7.15 pp · +286 eps · p = 5.14×10⁻⁴³</small>
        </div>
        <div class="summary-card accent">
          <span>4 Perturbations (8,000)</span>
          <strong>65.81%</strong>
          <small>+3.31 pp · +265 eps · p = 1.94×10⁻²⁴</small>
        </div>
        <div class="summary-card">
          <span>Standard LIBERO (2,000)</span>
          <strong>88.30%</strong>
          <small>−0.25 pp · 0.70% int. · p = 0.597 (n.s.)</small>
        </div>
        <div class="summary-card">
          <span>All Five Settings (10,000)</span>
          <strong>70.31%</strong>
          <small>+2.60 pp · +260 eps · p = 8.42×10⁻²²</small>
        </div>
      </div>
    </div>`;
}

function ablationMarkup() {
  return `
    <div class="result-panel" role="tabpanel">
      <div class="panel-intro">
        <div>
          <span class="panel-kicker">2,000 paired episodes · Reset indices 0–9</span>
          <h3>Why selectivity matters: rescuing more can lower overall success</h3>
          <p>
            Removing CTSA increases rescues among intervened episodes from 75 to 111, yet harms surge from 19 to 197,
            dragging overall success to 63.85%—below unassisted Direct (67.55%). Restoring CTSA cuts harmful
            interventions by <strong>90.4%</strong> and turns a −3.70 pp net loss into a +3.35 pp gain.
          </p>
        </div>
        <div class="big-number teal">
          <strong>−90.4%</strong>
          <span>Harmful interventions (197 → 19)</span>
        </div>
      </div>

      <div class="ablation-callout">
        <span>Core Finding</span>
        <p>
          <strong>91.5%</strong> of the 141 successes recovered by restoring CTSA occur on Object, Language, and
          Standard, where Direct already succeeds in 998/1,200 episodes. At nearly identical intervention rates
          (7.85% vs. 8.10%), S<sup>2</sup>Ctrl achieves <strong>7× as many net rescues</strong> as a 34-D
          geometry-only gate trained on the same LIBERO-90 counterfactuals (<strong>+56 vs. +8</strong>;
          70.90% vs. 68.40%, <em>p</em> = 5.45×10⁻⁵) and cuts harms from 124 to 19 vs. Tuned heuristic
          (<em>p</em> = 2.83×10⁻¹²).
        </p>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Variant</th>
              <th>Pos.</th>
              <th>Task</th>
              <th>Obj.</th>
              <th>Lang.</th>
              <th>Pro</th>
              <th>Std.</th>
              <th>All-5</th>
              <th>Int. (%)</th>
              <th>R / H</th>
              <th>R − H</th>
            </tr>
          </thead>
          <tbody>
            <tr><th>Direct (π<sub>0.5</sub>)</th><td>41.00</td><td>47.25</td><td>73.25</td><td>87.00</td><td>62.13</td><td>89.25</td><td>67.55</td><td>0.00</td><td>—</td><td>—</td></tr>
            <tr class="group-row"><td colspan="11">Selectivity: geometric vs. learned gating</td></tr>
            <tr class="warn-row"><th>S<sup>2</sup>Ctrl w/o CTSA</th><td>43.00</td><td>59.25</td><td>61.75</td><td>75.25</td><td>59.81</td><td>80.00</td><td>63.85</td><td>21.90</td><td>111 / 197</td><td class="gain-neg">−86</td></tr>
            <tr><th>Tuned heuristic (no CTSA)</th><td>46.25</td><td>55.75</td><td>67.00</td><td>79.00</td><td>62.00</td><td>81.25</td><td>65.85</td><td>15.25</td><td>87 / 124</td><td class="gain-neg">−37</td></tr>
            <tr><th>S<sup>2</sup>Ctrl w/o grasp recovery</th><td>49.50</td><td>55.50</td><td>72.00</td><td>86.00</td><td>65.75</td><td>90.25</td><td>70.65</td><td>7.50</td><td>71 / 23</td><td class="gain-pos">+48</td></tr>
            <tr><th>Geometry-only gate (34D MLP)</th><td>50.00</td><td>49.00</td><td>73.00</td><td>83.00</td><td>63.75</td><td>87.00</td><td>68.40</td><td>8.10</td><td>54 / 46</td><td class="gain-pos">+8</td></tr>
            <tr class="highlight"><th>S<sup>2</sup>Ctrl (Full)</th><td>49.25</td><td>56.00</td><td>73.50</td><td>86.00</td><td>66.19</td><td>89.75</td><td>70.90</td><td>7.85</td><td>75 / 19</td><td class="gain-pos">+56</td></tr>
            <tr class="group-row"><td colspan="11">Steering scope and component ablations</td></tr>
            <tr><th>Destination-only (no CTSA)</th><td>50.50</td><td>48.50</td><td>75.25</td><td>86.75</td><td>65.25</td><td>90.25</td><td>70.25</td><td>5.10</td><td>50 / 9</td><td class="gain-pos">+41</td></tr>
            <tr><th>w/o target redirection</th><td>49.25</td><td>50.75</td><td>75.25</td><td>87.25</td><td>65.63</td><td>89.50</td><td>70.40</td><td>4.90</td><td>54 / 5</td><td class="gain-pos">+49</td></tr>
            <tr><th>w/o destination redirection</th><td>42.25</td><td>52.25</td><td>71.00</td><td>85.50</td><td>62.75</td><td>88.50</td><td>67.90</td><td>2.55</td><td>23 / 14</td><td class="gain-pos">+9</td></tr>
            <tr class="group-row"><td colspan="11">Grounding analysis</td></tr>
            <tr class="highlight-teal"><th>S<sup>2</sup>Ctrl + Oracle 3D anchors</th><td>52.00</td><td>50.75</td><td>74.25</td><td>86.25</td><td>65.81</td><td>90.00</td><td>70.65</td><td>6.80</td><td>67 / 5</td><td class="gain-pos">+62</td></tr>
          </tbody>
        </table>
      </div>
      <p class="table-note">
        R / H counts paired rescues and harms relative to Direct among intervened episodes. Oracle 3D coordinates reduce
        harms from 19 to 5 without surpassing full S<sup>2</sup>Ctrl's overall success (70.65% vs. 70.90%).
      </p>
    </div>`;
}

function liveMarkup() {
  return `
    <div class="result-panel" role="tabpanel">
      <div class="panel-intro">
        <div>
          <span class="panel-kicker">240 matched Position &amp; Task episodes · Live concurrent vLLM serving</span>
          <h3>Non-blocking real-time efficiency vs. synchronous multi-turn agents</h3>
          <p>
            Under live concurrent serving on NVIDIA A800 GPUs, S<sup>2</sup>Ctrl keeps VLM inference completely off the
            control critical path (&lt;0.1 ms mean wait). Using the 3× smaller Qwen3.5-9B cuts median anchor latency
            from 3.44 s to 1.57 s, delivering <strong>52.92%</strong> live success within the standard 1× budget in
            <strong>15.3 s/episode</strong>—outperforming Harness VLA through its 5× budget while using
            <strong>&gt;6,000× fewer input tokens</strong>.
          </p>
        </div>
        <div class="big-number teal">
          <strong>144×</strong>
          <span>Faster wall time than 10k-cap Harness VLA</span>
        </div>
      </div>

      <div class="ablation-callout teal">
        <span>Zero Blocking</span>
        <p>
          Reaching 54.17% under Harness VLA's 10,000-step cap requires <strong>2,204.4 s/ep</strong>, with
          <strong>94.9% (2,091.4 s)</strong> spent stalled waiting across 48.8 VLM turns and 2.53M input tokens.
          Live S<sup>2</sup>Ctrl (9B) runs in <strong>15.3 s/ep</strong> with <strong>0.0 s wait</strong>,
          <strong>418 input tokens</strong>, and <strong>0.12 ms/step</strong> amortized CTSA overhead.
        </p>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Controller</th>
              <th>Step Cap</th>
              <th>Solved</th>
              <th>Pos.</th>
              <th>Task</th>
              <th>Mean (%)</th>
              <th>Steps/ep</th>
              <th>Time (s)</th>
              <th>VLM Wait (s)</th>
              <th>In Tok/ep</th>
            </tr>
          </thead>
          <tbody>
            <tr><th>Direct (RLinf π<sub>0.5</sub>)</th><td>1×</td><td>113/240</td><td>43.33</td><td>50.83</td><td>47.08</td><td>261.5</td><td>—</td><td>0.0</td><td>0</td></tr>
            <tr><th>Harness VLA</th><td>1×</td><td>39/240</td><td>14.17</td><td>18.33</td><td>16.25</td><td>305.3</td><td>—</td><td>—</td><td>—</td></tr>
            <tr><th>Harness VLA</th><td>4×</td><td>116/240</td><td>43.33</td><td>53.33</td><td>48.33</td><td>790.2</td><td>—</td><td>—</td><td>—</td></tr>
            <tr><th>Harness VLA</th><td>5×</td><td>121/240</td><td>45.00</td><td>55.83</td><td>50.42</td><td>870.1</td><td>—</td><td>—</td><td>—</td></tr>
            <tr class="warn-row"><th>Harness VLA</th><td>10,000</td><td>130/240</td><td>49.17</td><td>59.17</td><td>54.17</td><td>1,000.6</td><td>2,204.4</td><td>2,091.4</td><td>2,526,367</td></tr>
            <tr class="highlight"><th>S<sup>2</sup>Ctrl (Live, 27B)</th><td>1×</td><td>120/240</td><td>49.17</td><td>50.83</td><td>50.00</td><td>257.0</td><td>16.6</td><td>0.0</td><td>418</td></tr>
            <tr class="highlight-teal"><th>S<sup>2</sup>Ctrl (Live, 9B)</th><td>1×</td><td>127/240</td><td>48.33</td><td>57.50</td><td>52.92</td><td>255.3</td><td>15.3</td><td>0.0</td><td>418</td></tr>
            <tr class="highlight"><th>S<sup>2</sup>Ctrl (Controlled, 27B, step 15)</th><td>1×</td><td>133/240</td><td>50.83</td><td>60.00</td><td>55.42</td><td>256.7</td><td>—</td><td>0.0</td><td>—</td></tr>
          </tbody>
        </table>
      </div>
      <p class="table-note">
        Under non-blocking execution, timely pre-grasp anchor delivery (Qwen3.5-9B arriving at median step 16 vs.
        Qwen3.8-27B at step 33) can outweigh raw VLM scale—highlighting the latency-capacity trade-off demonstrated in
        Live Demos 04 and 05 above.
      </p>
    </div>`;
}

function transferMarkup() {
  return `
    <div class="result-panel" role="tabpanel">
      <div class="panel-intro">
        <div>
          <span class="panel-kicker">Zero gradient updates · Frozen 1.71M CTSA checkpoint</span>
          <h3>Zero-retraining transfer across VLM scales and VLA implementations</h3>
          <p>
            Keeping CTSA's 1.71M weights, feature normalization statistics, and LIBERO-90 thresholds completely frozen,
            we swap out either the VLM (3× smaller Qwen3.5-9B) or the policy implementation (independently trained
            LeRobot π<sub>0.5</sub>) and observe consistent, statistically significant gains on both.
          </p>
        </div>
        <div class="big-number">
          <strong>0 updates</strong>
          <span>Same frozen CTSA weights &amp; thresholds</span>
        </div>
      </div>

      <div class="table-wrap">
        <table class="dense-table">
          <thead>
            <tr>
              <th>π<sub>0.5</sub></th>
              <th>VLM</th>
              <th>Δ P+T</th>
              <th>Pro (D → S)</th>
              <th>Δ Pro</th>
              <th><em>p</em> (Pro)</th>
              <th>Std. (D → S)</th>
              <th>All-5 (D → S)</th>
              <th>R / H</th>
            </tr>
          </thead>
          <tbody>
            <tr class="highlight">
              <th>RLinf (Default)</th>
              <td>Qwen3.8-27B</td>
              <td class="gain-pos">+8.50</td>
              <td>62.13 → 66.19</td>
              <td class="gain-pos">+4.06</td>
              <td>8.09×10⁻⁸</td>
              <td>89.25 → 89.75</td>
              <td>67.55 → 70.90</td>
              <td>75 / 19</td>
            </tr>
            <tr class="highlight-teal">
              <th>RLinf (Cross-VLM)</th>
              <td>Qwen3.5-9B</td>
              <td class="gain-pos">+3.63</td>
              <td>62.13 → 63.75</td>
              <td class="gain-pos">+1.63</td>
              <td>0.022</td>
              <td>89.25 → 87.00</td>
              <td>67.55 → 68.40</td>
              <td>44 / 37</td>
            </tr>
            <tr class="highlight-teal">
              <th>LeRobot (Cross-VLA)</th>
              <td>Qwen3.8-27B</td>
              <td class="gain-pos">+4.88</td>
              <td>55.94 → 57.94</td>
              <td class="gain-pos">+2.00</td>
              <td>3.13×10⁻⁴</td>
              <td>97.75 → 96.50</td>
              <td>64.30 → 65.65</td>
              <td>45 / 6</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="table-note">
        On LeRobot π<sub>0.5</sub> Position perturbations alone, frozen S<sup>2</sup>Ctrl achieves
        <strong>29 rescues and zero harms (+6.50 pp)</strong>. On LeRobot Standard, S<sup>2</sup>Ctrl intervenes in
        only 1 of 400 episodes with 0 rescues and 0 harms (0/0).
      </p>
    </div>`;
}

const benchmarkRenderers = {
  main: mainMarkup,
  ablation: ablationMarkup,
  live: liveMarkup,
  transfer: transferMarkup,
};

const benchmarkPanel = document.querySelector("#benchmark-panel");

function renderBenchmark() {
  benchmarkPanel.innerHTML = benchmarkRenderers[activeBenchmark]();
  document.querySelectorAll("[data-benchmark]").forEach((btn) => {
    const isActive = btn.dataset.benchmark === activeBenchmark;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  });
}

function renderDemo(index, autoplay = false) {
  activeDemoIndex = (index + liveDemos.length) % liveDemos.length;
  const item = liveDemos[activeDemoIndex];
  const player = document.querySelector("#demo-video");
  const source = document.querySelector("#demo-video-source");

  source.src = item.file;
  player.setAttribute("aria-label", item.title);
  player.load();
  if (autoplay) {
    player.play().catch(() => {});
  }

  document.querySelector("#demo-title").textContent = item.title;
  document.querySelector("#demo-caption").innerHTML = item.caption;
  document.querySelector("#demo-direct-link").href = item.file;
  document.querySelector("#demo-badges").innerHTML = item.badges
    .map((b) => `<span class="telemetry-chip ${b.tone}">${b.text}</span>`)
    .join("");
  document.querySelector("#demo-metrics").innerHTML = item.metrics
    .map(
      (m) => `
      <div class="demo-metric-pill ${m.tone}">
        <span>${m.label}</span>
        <strong>${m.value}</strong>
      </div>`
    )
    .join("");

  document.querySelectorAll("[data-demo-index]").forEach((btn) => {
    const isActive = Number(btn.dataset.demoIndex) === activeDemoIndex;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  });
}

document.querySelectorAll("[data-benchmark]").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeBenchmark = btn.dataset.benchmark;
    renderBenchmark();
  });
});

benchmarkPanel.addEventListener("click", (event) => {
  const subBtn = event.target.closest("[data-main-sub]");
  if (!subBtn) return;
  activeMainSubtab = subBtn.dataset.mainSub;
  renderBenchmark();
});

document.querySelectorAll("[data-demo-index]").forEach((btn) => {
  btn.addEventListener("click", () => {
    renderDemo(Number(btn.dataset.demoIndex), true);
  });
});

document.querySelector("#demo-prev").addEventListener("click", () => {
  renderDemo(activeDemoIndex - 1, true);
});

document.querySelector("#demo-next").addEventListener("click", () => {
  renderDemo(activeDemoIndex + 1, true);
});

const header = document.querySelector(".site-header");
const menuToggle = document.querySelector(".menu-toggle");
if (menuToggle && header) {
  menuToggle.addEventListener("click", () => {
    const open = header.classList.toggle("menu-open");
    menuToggle.setAttribute("aria-expanded", String(open));
  });
  header.querySelectorAll("nav a").forEach((link) => {
    link.addEventListener("click", () => {
      header.classList.remove("menu-open");
      menuToggle.setAttribute("aria-expanded", "false");
    });
  });
}

const copyBtn = document.querySelector("#copy-bibtex");
if (copyBtn) {
  copyBtn.addEventListener("click", async () => {
    const text = document.querySelector("#bibtex-block").innerText;
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.classList.add("copied");
      copyBtn.querySelector(".copy-label").textContent = "Copied ✓";
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.querySelector(".copy-label").textContent = "Copy BibTeX";
      }, 2000);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(document.querySelector("#bibtex-block"));
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
    }
  });
}

const lightbox = document.querySelector("#lightbox");
const lightboxImg = document.querySelector("#lightbox-img");
const lightboxCaption = document.querySelector("#lightbox-caption");
const lightboxClose = document.querySelector("#lightbox-close");

function closeLightbox() {
  lightbox.hidden = true;
  document.body.style.overflow = "";
}

document.querySelectorAll(".zoomable").forEach((el) => {
  el.addEventListener("click", () => {
    lightboxImg.src = el.dataset.lightboxSrc;
    lightboxImg.alt = el.dataset.lightboxCaption || "";
    lightboxCaption.textContent = el.dataset.lightboxCaption || "";
    lightbox.hidden = false;
    document.body.style.overflow = "hidden";
  });
});

lightboxClose.addEventListener("click", closeLightbox);
lightbox.addEventListener("click", (event) => {
  if (event.target === lightbox) closeLightbox();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !lightbox.hidden) closeLightbox();
});

renderBenchmark();
renderDemo(0, false);
