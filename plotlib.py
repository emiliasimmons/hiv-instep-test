"""
Plotting utilities for HIV-INSTEP experiments.

Provides reusable plot functions that accept parsimmon SimResult objects
and generate comparison figures across experiment arms.
"""

import numpy as np
import matplotlib.pyplot as plt

DISEASE_COLORS = {
    'hiv': '#e41a1c',
    'ng': '#377eb8',
    'ct': '#4daf4a',
    'syph': '#ff7f00',
    'tv': '#984ea3',
}

DISEASES = [
    ('diseases.hiv.results.prevalence', 'HIV', 'hiv'),
    ('diseases.ng.results.prevalence', 'NG', 'ng'),
    ('diseases.ct.results.prevalence', 'CT', 'ct'),
    ('diseases.syph.results.prevalence', 'Syphilis', 'syph'),
    ('diseases.tv.results.prevalence', 'TV', 'tv'),
]


def style():
    plt.rcParams.update({
        'figure.figsize': (12, 8),
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'legend.fontsize': 9,
        'figure.dpi': 150,
        'savefig.dpi': 200,
        'savefig.bbox': 'tight',
    })


def _get_result(sim, key):
    """Navigate a dotted key to extract a result array from a sim."""
    obj = sim
    for part in key.split('.'):
        if hasattr(obj, part):
            obj = getattr(obj, part)
        elif isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            return None
    return obj


def seed_stats(sims, key):
    """
    Compute (tvec, mean, lo, hi) across seeds for a result key.

    Args:
        sims: iterable of completed sim objects (one per seed).
        key:  dotted path to a result array, e.g.
              ``'diseases.hiv.results.prevalence'``.

    Returns:
        (tvec, mean, lo, hi) or (None, None, None, None) if no data.
    """
    values = []
    tvec = None
    for sim in sims:
        result = _get_result(sim, key)
        if result is not None:
            values.append(np.array(result))
            if tvec is None:
                tvec = np.array(sim.t.yearvec)

    if not values:
        return None, None, None, None

    arr = np.array(values)
    mean = np.mean(arr, axis=0)
    lo = np.percentile(arr, 2.5, axis=0)
    hi = np.percentile(arr, 97.5, axis=0)
    return tvec, mean, lo, hi


def _agent_counts(sim, tracker_name, field):
    """Per-agent cumulative count from a tracker for alive agents."""
    tracker = sim.analyzers[tracker_name]
    raw = np.asarray(getattr(tracker, field)[sim.people.auids])
    return np.nan_to_num(raw, nan=0.0).astype(int)


def _agent_counts_in_window(sim, tracker_name, field, start_ti, end_ti):
    """Per-agent event count from a tracker's event log within [start_ti, end_ti]."""
    tracker = sim.analyzers[tracker_name]
    n_raw = len(getattr(tracker, field).raw)
    counts = np.zeros(n_raw, dtype=int)
    for uids, ti in tracker._events:
        if start_ti <= ti <= end_ti:
            np.add.at(counts, uids, 1)
    return counts[sim.people.auids]


def _agent_dx_counts(sim):
    return _agent_counts(sim, 'diagnosis_tracker', 'n_diagnoses')


def _agent_dx_in_window(sim, start_ti, end_ti):
    return _agent_counts_in_window(sim, 'diagnosis_tracker', 'n_diagnoses', start_ti, end_ti)


def _dx_bars(ax, counts_per_seed, max_bin, min_bin, offset, width, label):
    bins = np.arange(min_bin, max_bin + 2) - 0.5
    x = np.arange(min_bin, max_bin + 1)

    hist_counts = []
    for counts in counts_per_seed:
        capped = np.minimum(counts, max_bin).astype(int)
        h, _ = np.histogram(capped, bins=bins)
        hist_counts.append(h)

    if not hist_counts:
        return

    mean_h = np.mean(hist_counts, axis=0)
    ax.bar(x + offset, mean_h, width, label=label, alpha=0.7)

    tick_labels = [str(v) for v in range(min_bin, max_bin)] + [f'{max_bin}+']
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=8)


def prevalence(results):
    """All disease prevalences on a single panel, both arms."""
    fig, ax = plt.subplots()
    linestyles = ['-', '--', ':', '-.']

    for i, (arm, group_results) in enumerate(results.groups.items()):
        sims = list(group_results)
        ls = linestyles[i % len(linestyles)]
        alpha = 0.15 if i == 0 else 0.08
        for key, label, ckey in DISEASES:
            tvec, mean, lo, hi = seed_stats(sims, key)
            if tvec is None:
                continue
            color = DISEASE_COLORS[ckey]
            ax.plot(tvec, mean, color=color, linestyle=ls, linewidth=1.5,
                    label=f'{label} ({arm})')
            ax.fill_between(tvec, lo, hi, color=color, alpha=alpha)

    ax.set_xlabel('Year')
    ax.set_ylabel('Prevalence')
    ax.set_title('Disease prevalence')
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    return fig


def incidence(results):
    """HIV new infections over time by arm with seed bands."""
    fig, ax = plt.subplots()
    for arm, group_results in results.groups.items():
        sims = list(group_results)
        tvec, mean, lo, hi = seed_stats(sims, 'diseases.hiv.results.new_infections')
        if tvec is None:
            continue
        ax.plot(tvec, mean, label=arm, linewidth=2)
        ax.fill_between(tvec, lo, hi, alpha=0.15)

    ax.set_xlabel('Year')
    ax.set_ylabel('New HIV infections')
    ax.set_title('HIV incidence')
    ax.legend()
    plt.tight_layout()
    return fig


def _agent_inf_counts(sim):
    return _agent_counts(sim, 'infection_tracker', 'n_infections')


def _agent_inf_in_window(sim, start_ti, end_ti):
    return _agent_counts_in_window(sim, 'infection_tracker', 'n_infections', start_ti, end_ti)


def _count_histogram(results, agent_window_fn, tracker_name, xlabel,
                     window_years=20, max_bin=10):
    """Shared logic for diagnosis_histogram and incidence_histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    arms = list(results.groups.keys())
    n_arms = len(arms)
    width = 0.8 / n_arms

    first_sim = list(results.groups[arms[0]])[0]
    end_year = int(first_sim.t.yearvec[-1])
    start_year = end_year - window_years
    steps_per_year = int(1.0 / first_sim.t.dt_year)
    end_ti = first_sim.t.npts - 1
    window_start_ti = max(0, end_ti - window_years * steps_per_year)
    year_start_ti = max(0, end_ti - steps_per_year)

    for i, arm in enumerate(arms):
        sims = list(results.groups[arm])
        offset = (i - (n_arms - 1) / 2) * width

        _dx_bars(axes[0], [agent_window_fn(s, window_start_ti, end_ti) for s in sims],
                 max_bin, 1, offset, width, arm)
        _dx_bars(axes[1], [agent_window_fn(s, year_start_ti, end_ti) for s in sims],
                 max_bin, 1, offset, width, arm)

    axes[0].set_title(f'{start_year}\u2013{end_year}')
    axes[1].set_title(f'{end_year}')
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.set_ylabel('People')
        ax.legend()
    plt.tight_layout()
    return fig


def diagnosis_histogram(results, window_years=20, max_bin=10):
    """Per-agent STI diagnosis count distribution (1x2): windowed and last year."""
    return _count_histogram(results, _agent_dx_in_window, 'diagnosis_tracker',
                            'Number of STI diagnoses', window_years, max_bin)


def incidence_histogram(results, window_years=20, max_bin=10):
    """Per-agent STI infection count distribution (1x2): windowed and last year."""
    return _count_histogram(results, _agent_inf_in_window, 'infection_tracker',
                            'Number of STI infections', window_years, max_bin)


def prep_and_averted(results):
    """PrEP enrollment and cumulative HIV infections by arm (1x2)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for arm, group_results in results.groups.items():
        sims = list(group_results)

        tvec, mean, lo, hi = seed_stats(sims, 'interventions.prep.results.n_on_prep')
        if tvec is not None:
            axes[0].plot(tvec, mean, label=arm, linewidth=2)
            axes[0].fill_between(tvec, lo, hi, alpha=0.15)

        tvec, mean, lo, hi = seed_stats(sims, 'diseases.hiv.results.cum_infections')
        if tvec is not None:
            axes[1].plot(tvec, mean, label=arm, linewidth=2)
            axes[1].fill_between(tvec, lo, hi, alpha=0.15)

    axes[0].set_xlabel('Year')
    axes[0].set_ylabel('People on PrEP')
    axes[0].set_title('PrEP enrollment')
    axes[0].legend()

    axes[1].set_xlabel('Year')
    axes[1].set_ylabel('Cumulative HIV infections')
    axes[1].set_title('Cumulative HIV infections')
    axes[1].legend()

    plt.tight_layout()
    return fig


def infection_concentration(results):
    """HIV prevalence at end of sim, stratified by STI diagnosis count."""
    fig, ax = plt.subplots()

    bucket_labels = ['0', '1', '2', '3+']
    arms = list(results.groups.keys())
    n_arms = len(arms)
    width = 0.8 / n_arms
    x = np.arange(len(bucket_labels))

    for i, arm in enumerate(arms):
        sims = list(results.groups[arm])
        bucket_prevs = {b: [] for b in bucket_labels}

        for sim in sims:
            n_dx = _agent_dx_counts(sim)
            hiv = np.asarray(sim.diseases.hiv.infected[sim.people.auids])

            for val, label in [(0, '0'), (1, '1'), (2, '2')]:
                mask = n_dx == val
                bucket_prevs[label].append(hiv[mask].mean() if mask.sum() else 0)

            mask_3p = n_dx >= 3
            bucket_prevs['3+'].append(hiv[mask_3p].mean() if mask_3p.sum() else 0)

        means = [np.mean(bucket_prevs[b]) for b in bucket_labels]
        offset = (i - (n_arms - 1) / 2) * width
        ax.bar(x + offset, means, width, label=arm, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(bucket_labels)
    ax.set_xlabel('Number of STI diagnoses')
    ax.set_ylabel('HIV prevalence')
    ax.set_title('HIV prevalence by STI diagnosis history')
    ax.legend()
    plt.tight_layout()
    return fig


def _fmt(n):
    """Format a count for display: integers with comma grouping."""
    if n >= 1:
        return f'{n:,.0f}'
    if n > 0:
        return f'{n:.1f}'
    return '0'


def cascade_sankey(results, last_years=10):
    """
    Care cascade Sankey diagram, two panels: one per experimental arm.

    Shows per-disease new infections flowing through the care cascade:
    Disease -> Symptomatic/Asymptomatic -> Care-seeking -> Diagnosed ->
    Treated, with leakage to Untreated at each step.  In arms with screening,
    asymptomatic infections can additionally be found via screening and routed
    to treatment.

    Requires plotly (no kaleido needed if saved as HTML).

    Args:
        results:    parsimmon SimResult object with a ``groups`` dict of
                    ``{arm_name: list_of_sims}``.
        last_years: number of years at the end of the simulation to include
                    in the flow totals (default 10).

    Returns:
        plotly Figure object (two-panel Sankey).
    """
    import plotly.graph_objects as go

    STI_NAMES   = ['ng', 'ct', 'syph', 'tv']
    STI_LABELS  = {'ng': 'NG', 'ct': 'CT', 'syph': 'Syphilis', 'tv': 'TV'}
    RAW_KEYS    = ('new_infections', 'new_symptomatic', 'new_care_seekers',
                   'dx_total', 'dx_screening', 'treated')

    arms = list(results.groups.keys())
    fig = go.Figure()

    for panel_idx, arm in enumerate(arms):
        sims = list(results.groups[arm])

        per_disease = {d: {k: 0.0 for k in RAW_KEYS} for d in STI_NAMES}
        for sim in sims:
            ct_data = sim.analyzers.cascade_tracker._data
            steps_per_year = int(1.0 / sim.t.dt_year)
            start_ti = max(0, sim.t.npts - last_years * steps_per_year)
            for dname in STI_NAMES:
                d = ct_data[dname]
                for key in RAW_KEYS:
                    per_disease[dname][key] += float(d[key][start_ti:].sum())

        n_seeds = len(sims)
        for dname in STI_NAMES:
            for key in RAW_KEYS:
                per_disease[dname][key] /= n_seeds
            # derive syndromic diagnoses at plot time
            per_disease[dname]['dx_syndromic'] = (
                per_disease[dname]['dx_total'] - per_disease[dname]['dx_screening']
            )

        disease_symp, disease_asymp = {}, {}
        for dname in STI_NAMES:
            symp = per_disease[dname]['new_symptomatic']
            disease_symp[dname]  = symp
            disease_asymp[dname] = max(0.0, per_disease[dname]['new_infections'] - symp)

        total_infections = sum(per_disease[d]['new_infections'] for d in STI_NAMES)
        total_symp       = sum(disease_symp.values())
        total_asymp      = sum(disease_asymp.values())

        # clamp to enforce conservation
        raw_care_seekers  = sum(per_disease[d]['new_care_seekers'] for d in STI_NAMES)
        raw_dx_syndromic  = sum(per_disease[d]['dx_syndromic']     for d in STI_NAMES)
        raw_dx_screening  = sum(per_disease[d]['dx_screening']     for d in STI_NAMES)

        total_care_seekers     = min(raw_care_seekers, total_symp)
        total_not_care_seeking = total_symp - total_care_seekers
        total_dx_syndromic     = min(raw_dx_syndromic, total_care_seekers)
        total_not_diagnosed    = total_care_seekers - total_dx_syndromic
        total_dx_screening     = min(raw_dx_screening, total_asymp)

        has_screening = total_dx_screening > 0

        syndromic_to_treated  = total_dx_syndromic
        screening_to_treated  = total_dx_screening
        asymp_to_untreated    = total_asymp - total_dx_screening if has_screening else total_asymp

        IDX = dict(
            symp=4, asymp=5, care=6, no_care=7,
            dx=8, no_dx=9, treated=10, untreated=11, screened=12,
        )

        node_vals = {
            0: per_disease['ng']['new_infections'],
            1: per_disease['ct']['new_infections'],
            2: per_disease['syph']['new_infections'],
            3: per_disease['tv']['new_infections'],
            IDX['symp']:       total_symp,
            IDX['asymp']:      total_asymp,
            IDX['care']:       total_care_seekers,
            IDX['no_care']:    total_not_care_seeking,
            IDX['dx']:         total_dx_syndromic + (total_dx_screening if has_screening else 0),
            IDX['no_dx']:      total_not_diagnosed,
            IDX['treated']:    syndromic_to_treated + (screening_to_treated if has_screening else 0),
            IDX['untreated']:  total_not_care_seeking + total_not_diagnosed + asymp_to_untreated,
        }
        if has_screening:
            node_vals[IDX['screened']] = total_dx_screening

        def pct(val):
            return f'{val / total_infections * 100:.0f}%' if total_infections else ''

        base_labels = [STI_LABELS[d] for d in STI_NAMES] + [
            'Symptomatic', 'Asymptomatic',
            'Care-seeking', 'Not care-seeking',
            'Diagnosed', 'Not diagnosed',
            'Treated', 'Untreated',
        ]
        if has_screening:
            base_labels.append('Screened')

        node_labels = []
        for i, lbl in enumerate(base_labels):
            v = node_vals.get(i, 0)
            node_labels.append(f'{lbl}<br>{_fmt(v)}  ({pct(v)})')

        node_colors = [
            '#e41a1c', '#ff7f00', '#984ea3', '#377eb8',  # NG CT Syph TV
            '#ff6b35', '#4ecdc4',                         # symptomatic, asymptomatic
            '#ffd166', '#adb5bd',                         # care-seeking, not
            '#06d6a0', '#ef476f',                         # diagnosed, not diagnosed
            '#2d6a4f', '#6c757d',                         # treated, untreated
        ]
        if has_screening:
            node_colors.append('#118ab2')

        sources, targets, values, link_colors = [], [], [], []

        def add(src, tgt, val, color):
            if val > 0:
                sources.append(src); targets.append(tgt)
                values.append(val); link_colors.append(color)

        for i, dname in enumerate(STI_NAMES):
            add(i, IDX['symp'],  disease_symp[dname],  'rgba(255,107,53,0.30)')
            add(i, IDX['asymp'], disease_asymp[dname], 'rgba(78,205,196,0.30)')

        add(IDX['symp'], IDX['care'],    total_care_seekers,     'rgba(255,209,102,0.40)')
        add(IDX['symp'], IDX['no_care'], total_not_care_seeking, 'rgba(173,181,189,0.35)')

        add(IDX['care'], IDX['dx'],    total_dx_syndromic,  'rgba(6,214,160,0.40)')
        add(IDX['care'], IDX['no_dx'], total_not_diagnosed, 'rgba(239,71,111,0.35)')

        add(IDX['no_care'], IDX['untreated'], total_not_care_seeking,  'rgba(108,117,125,0.25)')
        add(IDX['no_dx'],   IDX['untreated'], total_not_diagnosed,     'rgba(108,117,125,0.25)')

        if has_screening:
            add(IDX['asymp'],    IDX['screened'], total_dx_screening,  'rgba(17,138,178,0.40)')
            add(IDX['screened'], IDX['dx'],       screening_to_treated,'rgba(6,214,160,0.40)')
            add(IDX['asymp'],    IDX['untreated'], asymp_to_untreated,'rgba(108,117,125,0.25)')
            add(IDX['dx'],      IDX['treated'],   syndromic_to_treated + screening_to_treated, 'rgba(45,106,79,0.40)')
        else:
            add(IDX['dx'],      IDX['treated'],   syndromic_to_treated,    'rgba(45,106,79,0.40)')
            add(IDX['asymp'], IDX['untreated'], asymp_to_untreated, 'rgba(108,117,125,0.25)')

        x0 = panel_idx * 0.52
        sankey = go.Sankey(
            arrangement='snap',
            domain=dict(x=[x0, x0 + 0.47], y=[0.06, 0.88]),
            node=dict(
                label=node_labels,
                color=node_colors,
                pad=35,
                thickness=22,
                line=dict(color='#333', width=0.5),
                hovertemplate='%{label}<extra></extra>',
            ),
            link=dict(
                source=sources, target=targets,
                value=values, color=link_colors,
                hovertemplate=(
                    '%{source.label} → %{target.label}'
                    '<br>%{value:,.0f} people<extra></extra>'
                ),
            ),
        )
        fig.add_trace(sankey)

    for i, arm in enumerate(arms):
        fig.add_annotation(
            text=f'<b>{arm}</b>', showarrow=False,
            x=i * 0.52 + 0.235, y=0.97,
            xref='paper', yref='paper',
            font=dict(size=15),
        )

    legend_parts = [
        ('#e41a1c', 'NG'), ('#ff7f00', 'CT'), ('#984ea3', 'Syphilis'),
        ('#377eb8', 'TV'), ('#ff6b35', 'Symptomatic'), ('#4ecdc4', 'Asymptomatic'),
        ('#2d6a4f', 'Treated'), ('#6c757d', 'Untreated'),
    ]
    legend_html = '  '.join(
        f'<span style="color:{c}">■</span> {lbl}' for c, lbl in legend_parts
    )
    fig.add_annotation(
        text=legend_html, showarrow=False,
        x=0.5, y=-0.01, xref='paper', yref='paper',
        font=dict(size=11), align='center',
    )

    fig.update_layout(
        title=dict(text='STI Care Cascade', x=0.5, font=dict(size=18)),
        font_size=11,
        width=1600, height=750,
        margin=dict(l=20, r=20, t=50, b=40),
        paper_bgcolor='white',
    )
    return fig


def diagnosis_proportion(results, last_years=20):
    """
    Diagnosis proportion by disease, one bar per arm.

    Grouped bar chart. X: diseases (NG, CT, Syph, TV). Y: total diagnoses
    (syndromic + screening) divided by new infections over the window.
    One bar per arm so the two strategies are directly comparable.
    """
    diseases = [('ng', 'NG'), ('ct', 'CT'), ('syph', 'Syphilis'), ('tv', 'TV')]
    arms = list(results.groups.keys())
    n_arms = len(arms)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(diseases))
    width = 0.8 / n_arms

    first_sim = list(results.groups[arms[0]])[0]
    end_year = int(first_sim.t.yearvec[-1])
    steps_per_year = int(1.0 / first_sim.t.dt_year)
    start_ti = max(0, first_sim.t.npts - last_years * steps_per_year)
    start_year = end_year - last_years

    for i, arm in enumerate(arms):
        sims = list(results.groups[arm])
        offset = (i - (n_arms - 1) / 2) * width
        proportions = []

        for dname, _ in diseases:
            seed_vals = []
            for sim in sims:
                ct_data = sim.analyzers.cascade_tracker._data
                total_dx = float(ct_data[dname]['dx_total'][start_ti:].sum())
                new_inf = float(ct_data[dname]['new_infections'][start_ti:].sum())
                seed_vals.append(total_dx / new_inf if new_inf > 0 else 0.0)
            proportions.append(np.mean(seed_vals))

        ax.bar(x + offset, proportions, width, label=arm, alpha=0.8)

    ax.set_xlabel('Disease')
    ax.set_ylabel('Diagnoses / Infections')
    ax.set_xticks(x)
    ax.set_xticklabels([dl for _, dl in diseases])
    ax.set_ylim(0, None)
    ax.legend()
    ax.set_title(f'Diagnosis Proportion by Disease ({start_year}\u2013{end_year})')
    plt.tight_layout()
    return fig


def _bin_agents(values, bins):
    """Count agents in each bin defined by consecutive bin edges."""
    counts, _ = np.histogram(values, bins=bins)
    return counts.astype(float)


def exposure_histogram(results, bins=None):
    """
    Exposure histogram and PrEP coverage by exposure level.

    Left: histogram of per-agent cumulative exposures (STI + HIV).
    Right: PrEP coverage among HIV-exposed agents by exposure bucket.
    """
    if bins is None:
        bins = [0, 1, 11, 21, 31, 41, 51, 61, 71, 81, np.inf]
    bin_labels = ['0', '1\u201310', '11\u201320', '21\u201330', '31\u201340',
                  '41\u201350', '51\u201360', '61\u201370', '71\u201380', '80+']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    arms = list(results.groups.keys())
    n_arms = len(arms)
    x = np.arange(len(bin_labels))
    width = 0.8 / n_arms

    for i, arm in enumerate(arms):
        sims = list(results.groups[arm])
        offset = (i - (n_arms - 1) / 2) * width

        exp_hists = []
        prep_coverages = []

        for sim in sims:
            et = sim.analyzers.exposure_tracker
            auids = sim.people.auids

            sti_exp = np.nan_to_num(np.asarray(et.sti_exposures[auids]), nan=0.0)
            hiv_exp = np.nan_to_num(np.asarray(et.hiv_exposures[auids]), nan=0.0)

            exp_hists.append(_bin_agents(sti_exp + hiv_exp, bins))

            on_prep = np.asarray(sim.interventions.prep.on_prep[auids])
            bin_idx = np.digitize(hiv_exp, bins) - 1
            bin_idx = np.clip(bin_idx, 0, len(bin_labels) - 1)
            bin_counts = np.bincount(bin_idx, minlength=len(bin_labels)).astype(float)
            prep_sums  = np.bincount(bin_idx, weights=on_prep, minlength=len(bin_labels))
            coverages = np.divide(prep_sums, bin_counts, out=np.zeros(len(bin_labels)), where=bin_counts > 0)
            prep_coverages.append(coverages)

        axes[0].bar(x + offset, np.mean(exp_hists, axis=0), width, label=arm, alpha=0.8)
        axes[1].bar(x + offset, np.mean(prep_coverages, axis=0), width, label=arm, alpha=0.8)

    axes[0].set_xlabel('Cumulative exposures')
    axes[0].set_ylabel('People')
    axes[0].set_title('Exposure Distribution')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bin_labels, fontsize=8, rotation=45, ha='right')
    axes[0].legend()

    axes[1].set_xlabel('HIV exposure bucket')
    axes[1].set_ylabel('PrEP coverage')
    axes[1].set_title('PrEP Coverage by Exposure Level')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bin_labels, fontsize=8, rotation=45, ha='right')
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    plt.tight_layout()
    return fig
