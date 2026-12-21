"""Data description: datasets of the MetaboNet release, participants, windows and
demographics per split.

describe_data reads the MetaboNet release files (PAPER_METABONET, paths separated by ':';
default data/metabonet_public_train.parquet and data/metabonet_public_test.parquet) and the
preprocessed splits (data/metabonet_{train,validation,test}.parquet, PAPER_PREPROCESSED),
and writes three CSVs to PAPER_DATA_DIR:

1. metabonet_datasets.csv: every dataset of the release, with its number of participants,
   how many are not on MDI, whether carbs are recorded, its license, and how many
   participants give at least one kept window in the end.
2. split_overview.csv: the final train / validation / test data: participants, windows,
   predicted values, time covered by the predictions, and descriptive statistics of the
   kept windows.
3. demographics.csv: participant characteristics (age, gender, race/ethnicity, BMI,
   diabetes duration, insulin delivery) per split and over all used participants, counting
   participants with at least one kept window. Demographics come from the release, one
   value per participant (median weight when it changes over time).

The CSVs also hold the test set split into known participants (MetaboNet's
subject_split_across_traintest: earlier rows in MetaboNet's train split, which go to our
training set) and novel participants (test rows only): columns test_known and test_novel.
The two tables only read the CSVs, so they can be rebuilt without the data.

    python paper/data_description.py [describe_data] [main_tab_data_splits]
        [supp_tab_datasets_original]
"""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common as C
from data.config import file_config
from data.windowing import PRED_LEN, SEQ_LEN, STEP, window_starts


METABONET = os.environ.get(
    'PAPER_METABONET', os.pathsep.join(str(C.ROOT / 'data' / f'metabonet_public_{s}.parquet')
                                       for s in ('train', 'test'))).split(os.pathsep)
PREPROCESSED = os.environ.get('PAPER_PREPROCESSED',
                              str(C.ROOT / 'data' / 'metabonet_{split}.parquet'))
SPLITS = ['train', 'validation', 'test']
# Display name, BibTeX key and license of each MetaboNet source_file.
# Keys follow the paper's bibliography; entries marked TODO are to be filled in.
DATASET_INFO = {
    'CTR3': ('CTR3', 'Zisser2014ClosedLoopChallenges', 'JAEB ToU'),
    'DCLP3': ('DCLP3', 'Brown2019SixMonthClosedLoop', 'JAEB ToU'),
    'DCLP5': ('DCLP5', 'Breton2020ClosedLoopChildren', 'JAEB ToU'),
    'Flair': ('FLAIR', 'Bergenstal2021FLAIR', 'JAEB ToU'),
    'IOBP2': ('IOBP2', 'Lynch2022BionicPancreas', 'JAEB ToU'),
    'Loop': ('Loop Observational Study', 'Lum2021LoopRealWorld', 'JAEB ToU'),
    'PEDAP': ('PEDAP', 'Wadwa2023PEDAP', 'JAEB ToU'),
    'ReplaceBG': ('ReplaceBG', 'Aleppo2017REPLACEBG', 'JAEB ToU'),
    'AZT1D': ('AZT1D', 'Khamesian2025-bh', 'CC BY 4.0'),
    'BrisT1D': ('BrisT1D', 'James2025BrisT1DOpenDataset', 'CC BY 4.0'),
    'HUPA-UCM': ('HUPA-UCM', 'HidalgoAlvaradoBotella2024HUPAUCM', 'CC BY 4.0'),
    'ShanghaiT1DM': ('Shanghai T1DM', 'zhao2022_shanghaiT1DM_T2DM', 'CC BY 4.0'),
    'T1D-UOM': ('T1D-UOM', 'AlsuhaymiBilalGarcia2025LongitudinalMultimodalDataset',
                'CC BY 4.0'),
    'OhioT1DM': ('OhioT1DM', 'Marling2020OhioT1DM', 'OhioT1DM DUA'),
    'SIESTA': ('SIESTA', 'TODO-SIESTA', 'TODO'),
}
ORDER = list(DATASET_INFO)
# Demographic columns of the MetaboNet release, as stored: age and age of
# diagnosis in years, height in feet, weight in pounds.
DEMO_COLS = ['age', 'gender', 'ethnicity', 'height', 'weight', 'age_of_diagnosis']


def raw_participants(paths: list[str]) -> pd.DataFrame:
    """One row per participant (source_file, id): MDI flag, carbs > 0 anywhere, test rows,
    demographics (first reported value; median for height and weight, which can change
    over time) and the first reported insulin delivery modality."""
    cols = ['source_file', 'id', 'carbs', 'insulin_delivery_device',
            'insulin_delivery_modality', 'is_test', 'subject_split_across_traintest',
            *DEMO_COLS]
    parts = []
    for path in paths:
        t = pq.read_table(path, columns=cols, read_dictionary=[
            'source_file', 'id', 'insulin_delivery_device', 'insulin_delivery_modality',
            'gender', 'ethnicity'])
        df = t.to_pandas()
        mdi = ((df['insulin_delivery_device'] == 'Multiple Daily Injections')
               | (df['insulin_delivery_modality'] == 'MDI')).fillna(False)
        g = pd.DataFrame({'source_file': df['source_file'].astype(str),
                          'id': df['id'].astype(str), 'mdi': mdi.to_numpy(),
                          'meal': (df['carbs'] > 0).to_numpy(),
                          'test': df['is_test'].fillna(False).to_numpy(),
                          'known': df['subject_split_across_traintest'].fillna(False)
                          .astype(bool).to_numpy(),
                          'modality': df['insulin_delivery_modality'].astype(object),
                          'gender': df['gender'].astype(object),
                          'ethnicity': df['ethnicity'].astype(object),
                          **{c: df[c] for c in ['age', 'height', 'weight',
                                                'age_of_diagnosis']}})
        parts.append(g.groupby(['source_file', 'id']).agg(
            mdi=('mdi', 'any'), meal=('meal', 'any'), test=('test', 'any'),
            known=('known', 'any'), rows=('mdi', 'size'), modality=('modality', 'first'),
            gender=('gender', 'first'),
            ethnicity=('ethnicity', 'first'), age=('age', 'first'),
            age_of_diagnosis=('age_of_diagnosis', 'first'), height=('height', 'median'),
            weight=('weight', 'median')))
        del df, t, g
    # A time-split participant appears in both files: keep the first reported values.
    p = pd.concat(parts).groupby(level=[0, 1]).agg(
        mdi=('mdi', 'any'), meal=('meal', 'any'), test=('test', 'any'),
        known=('known', 'any'), rows=('rows', 'sum'),
        **{c: (c, 'first') for c in ['modality', 'gender', 'ethnicity', 'age',
                                     'age_of_diagnosis', 'height', 'weight']})
    return p.reset_index()


def race_ethnicity(s) -> str:
    """Group MetaboNet's free-text race/ethnicity into the table's categories."""
    if not isinstance(s, str) or s.strip() in ('', 'Unknown/not reported'):
        return 'Not reported'
    parts = {x.strip().replace('African-American', 'African American') for x in s.split(',')}
    if 'Hispanic/Latino' in parts:
        return 'Hispanic/Latino'
    if len(parts) > 1 or 'More than one race' in parts:
        return 'Other or more than one race'
    (race,) = parts
    if race in ('White', 'Black/African American', 'Asian'):
        return race
    return 'Other or more than one race'


RACE_GROUPS = ['White', 'Black/African American', 'Asian', 'Hispanic/Latino',
               'Other or more than one race', 'Not reported']


def kept_windows(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Per participant: kept windows and statistics of the rows they use."""
    out = []
    for (ds, pt), pdf in df.groupby(['DatasetName', 'PtID'], sort=False, observed=True):
        r = {'DatasetName': ds, 'PtID': pt, 'days': len(pdf) / 288, 'windows': 0,
             'targets_observed': 0, 'input_rows': 0, 'input_observed': 0, 'n_cgm': 0,
             'sum_cgm': 0.0, 'below70': 0, 'in_range': 0, 'above180': 0,
             'meals': 0, 'covered_rows': 0}
        for _, seq in pdf.groupby('SequenceID', sort=False):
            starts = window_starts(seq, rules)
            if not len(starts):
                continue
            cgm = seq['CGM'].to_numpy()
            obs = seq['CGMObserved'].to_numpy()
            carbs = seq['Carbs'].to_numpy()
            used_in = np.zeros(len(seq), bool)    # input rows of the kept windows, once each
            used_all = np.zeros(len(seq), bool)   # input + target rows
            for s in starts:
                used_in[s:s + SEQ_LEN] = True
                used_all[s:s + SEQ_LEN + PRED_LEN] = True
            tgt = starts[:, None] + SEQ_LEN + np.arange(PRED_LEN)
            v = cgm[used_in & obs]
            r['windows'] += len(starts)
            r['targets_observed'] += int(obs[tgt].sum())
            r['input_rows'] += int(used_in.sum())
            r['input_observed'] += int((used_in & obs).sum())
            r['n_cgm'] += len(v)
            r['sum_cgm'] += float(v.sum())
            r['below70'] += int((v < 70).sum())
            r['in_range'] += int(((v >= 70) & (v <= 180)).sum())
            r['above180'] += int((v > 180).sum())
            r['meals'] += int((carbs[used_all] > 0).sum())
            r['covered_rows'] += int(used_all.sum())
        out.append(r)
    return pd.DataFrame(out)


def dataset_table(raw: pd.DataFrame, used: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sf in ORDER + sorted(set(raw['source_file']) - set(ORDER)):
        p = raw[raw['source_file'] == sf]
        if p.empty:
            continue
        name, key, lic = DATASET_INFO.get(sf, (sf, 'TODO', 'TODO'))
        carbs = bool(p['meal'].any())
        not_mdi = int((~p['mdi']).sum())
        rows.append({'dataset': name, 'source_file': sf, 'citation_key': key,
                     'subjects': len(p), 'not_mdi': not_mdi, 'carbs_available': carbs,
                     'license': lic, 'test_subjects': int(p['test'].sum()),
                     'preselected': 'yes' if carbs and not_mdi > 0 else 'no',
                     'preselected_subjects': not_mdi if carbs else 0,
                     'used_subjects': int((used['DatasetName'] == sf).sum())})
    t = pd.DataFrame(rows)
    total = {c: int(t[c].sum()) for c in ['subjects', 'not_mdi', 'test_subjects',
                                          'preselected_subjects', 'used_subjects']}
    return pd.concat([t, pd.DataFrame([{'dataset': 'Total', **total}])], ignore_index=True)


def split_table(kw: dict, frames: dict) -> pd.DataFrame:
    """Rows = quantities, columns = splits."""
    train_pts = set(zip(kw['train']['DatasetName'], kw['train']['PtID']))
    rows = {}
    for split in kw:
        k = kw[split]
        k = k[k['windows'] > 0]
        w = int(k['windows'].sum())
        n_cgm = k['n_cgm'].sum()
        pts = set(zip(k['DatasetName'], k['PtID']))
        loop_w = int(k.loc[k['DatasetName'] == 'Loop', 'windows'].sum())
        q1, med, q3 = np.percentile(k['windows'], [25, 50, 75])
        rows[split] = {
            'datasets': int(k['DatasetName'].nunique()),
            'participants': len(pts),
            'participants_also_in_train': len(pts & train_pts) if split.startswith('test') else np.nan,
            'days_of_data': float(frames[split].groupby('DatasetName').size().sum() / 288),
            'windows': w,
            'windows_per_participant_median': med,
            'windows_per_participant_q1': q1,
            'windows_per_participant_q3': q3,
            'windows_per_participant_mean': float(k['windows'].mean()),
            'windows_per_participant_sd': float(k['windows'].std(ddof=1)),
            'loop_window_pct': 100 * loop_w / w,
            'predicted_values': w * PRED_LEN,
            'measured_targets': int(k['targets_observed'].sum()),
            'measured_targets_pct': 100 * k['targets_observed'].sum() / (w * PRED_LEN),
            'prediction_hours': w * PRED_LEN * 5 / 60,
            'prediction_years': w * PRED_LEN * 5 / 60 / 24 / 365.25,
            'input_hours_distinct': float(k['input_rows'].sum() * 5 / 60),
            'input_cgm_interpolated_pct': 100 * (1 - k['input_observed'].sum()
                                                 / k['input_rows'].sum()),
            'mean_cgm': k['sum_cgm'].sum() / n_cgm,
            'tbr_pct': 100 * k['below70'].sum() / n_cgm,
            'tir_pct': 100 * k['in_range'].sum() / n_cgm,
            'tar_pct': 100 * k['above180'].sum() / n_cgm,
            'meals_per_day': k['meals'].sum() / (k['covered_rows'].sum() / 288),
        }
    return pd.DataFrame(rows)


def demographics_table(raw: pd.DataFrame, kw: dict) -> pd.DataFrame:
    """Rows = quantities, columns = splits and 'all' (unique used participants).

    Percentages of gender and insulin delivery are among participants with a reported
    value; race/ethnicity percentages are over all participants, with a 'Not reported'
    group. BMI is for adults (age >= 18) only."""
    d = raw.rename(columns={'source_file': 'DatasetName', 'id': 'PtID'}).copy()
    d['race'] = d['ethnicity'].map(race_ethnicity)
    d['bmi'] = 703 * d['weight'] / (12 * d['height']) ** 2   # lb / in^2 -> kg / m^2
    d['duration'] = d['age'] - d['age_of_diagnosis']
    groups = {s: kw[s].loc[kw[s]['windows'] > 0, ['DatasetName', 'PtID']] for s in kw}
    groups['all'] = pd.concat([groups[s] for s in SPLITS]).drop_duplicates()
    cols = {}
    for name, pts in groups.items():
        x = pts.merge(d, on=['DatasetName', 'PtID'], how='left', indicator=True)
        missing = int((x['_merge'] != 'both').sum())
        assert missing == 0, f'{name}: {missing} participants not in the MetaboNet release'
        r = {'participants': len(x)}

        def med_iqr(key, v):
            v = v.dropna()
            r[f'{key}_median'], r[f'{key}_q1'], r[f'{key}_q3'] = (
                np.percentile(v, [50, 25, 75]) if len(v) else (np.nan,) * 3)
            r[f'{key}_n'] = len(v)
            r[f'{key}_mean'] = v.mean() if len(v) else np.nan
            r[f'{key}_sd'] = v.std(ddof=1) if len(v) > 1 else np.nan

        med_iqr('age', x['age'])
        r['age_under18_pct'] = 100 * (x['age'].dropna() < 18).mean()
        g = x['gender'].dropna()
        r['gender_reported'] = len(g)
        for v in ['Female', 'Male', 'Non-binary']:
            r[f'gender_{v.lower()}_pct'] = 100 * (g == v).mean()
        r['gender_not_reported_pct'] = 100 * (1 - len(g) / len(x))
        for v in RACE_GROUPS:
            r[f'race_{v}_pct'] = 100 * (x['race'] == v).mean()
        med_iqr('bmi_adults', x.loc[x['age'] >= 18, 'bmi'])
        med_iqr('diabetes_duration', x['duration'])
        m = x['modality'].dropna()
        r['modality_reported'] = len(m)
        for v in ['AID', 'SAP']:
            r[f'modality_{v}_pct'] = 100 * (m == v).mean()
        r['modality_not_reported_pct'] = 100 * (1 - len(m) / len(x))
        cols[name] = r
    return pd.DataFrame(cols)


def describe_data():
    """Data description tables (CSV, in PAPER_DATA_DIR) read by the two tables below:
    metabonet_datasets.csv, split_overview.csv and demographics.csv."""
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = raw_participants(METABONET)

    cols = ['DatasetName', 'PtID', 'SequenceID', 'CGM', 'CGMObserved', 'Insulin',
            'Carbs', 'MinutesSinceMeal']
    frames, kw = {}, {}
    for split in SPLITS:
        path = PREPROCESSED.format(split=split)
        frames[split] = pd.read_parquet(path, columns=cols)
        frames[split]['DatasetName'] = frames[split]['DatasetName'].astype(str)
        frames[split]['PtID'] = frames[split]['PtID'].astype(str)
        kw[split] = kept_windows(frames[split], file_config(path)['window_selection'])
    assert STEP == PRED_LEN  # one window per hour: predictions do not overlap

    # Test split into known / novel participants (MetaboNet's flag, as in the metrics).
    known = set(zip(raw.loc[raw['known'], 'source_file'], raw.loc[raw['known'], 'id']))
    for name, keep in [('test_known', True), ('test_novel', False)]:
        for d, src in [(kw, kw['test']), (frames, frames['test'])]:
            is_known = [p in known for p in zip(src['DatasetName'], src['PtID'])]
            d[name] = src[np.array(is_known) == keep]

    used = pd.concat([kw[s][kw[s]['windows'] > 0] for s in SPLITS])[['DatasetName', 'PtID']]
    used = used.drop_duplicates()
    ds = dataset_table(raw, used)
    ds.to_csv(C.DATA_DIR / 'metabonet_datasets.csv', index=False)

    sp = split_table(kw, frames)
    sp.to_csv(C.DATA_DIR / 'split_overview.csv', index_label='quantity')

    dm = demographics_table(raw, kw)
    dm.to_csv(C.DATA_DIR / 'demographics.csv', index_label='quantity')
    print('written', C.DATA_DIR / 'metabonet_datasets.csv', 'split_overview.csv',
          'demographics.csv')


# ---- main_tab_data_splits
COLS = ['train', 'validation', 'test', 'test_known', 'test_novel']


# ---- supp_tab_datasets_original
DROP = ['SIESTA']
SEPARATE = ['OhioT1DM']


def row(r) -> str:
    carbs = r'$\checkmark$' if r['carbs_available'] in (True, 'True') else r'$\times$'
    return (f"{r['dataset']} & \\cite{{{r['citation_key']}}} & {int(r['subjects'])} & "
            f"{int(r['not_mdi'])} & {carbs} & {r['license']} & {int(r['used_subjects'])} \\\\")


def main_tab_data_splits():
    """Main table: train / validation / test (all, known, novel) after preprocessing.

    Reads split_overview.csv and demographics.csv written by describe_data
    (PAPER_DATA_DIR). Rows are grouped in three blocks (participants, forecast
    samples, glycemia); age and days per participant as mean (SD) and median [IQR]; definitions in the row
    labels, the caption only has the footnotes."""
    s = pd.read_csv(C.DATA_DIR / 'split_overview.csv', index_col='quantity')
    d = pd.read_csv(C.DATA_DIR / 'demographics.csv', index_col='quantity')

    def ints(t, r, scale=1.0):
        return [C.tex_int(int(t.loc[r, c] * scale + 0.5)) for c in COLS]

    def flt(t, r, k=1, scale=1.0):
        return [f'{t.loc[r, c] * scale:.{k}f}' for c in COLS]

    def med(t, r, scale=1.0):
        """Median row and [IQR] row below it (keeps the columns narrow)."""
        return ([f'{t.loc[f"{r}_median", c] * scale:.0f}' for c in COLS],
                [rf'\iqr{{{t.loc[f"{r}_q1", c] * scale:.0f}--{t.loc[f"{r}_q3", c] * scale:.0f}}}'
                 for c in COLS])

    def mean_sd(t, r, scale=1.0):
        return [rf'{t.loc[f"{r}_mean", c] * scale:.0f} \sd{{{t.loc[f"{r}_sd", c] * scale:.0f}}}'
                for c in COLS]

    n_known = int(s.loc['participants', 'test_known'])
    # known test participants: their first half is in the training set
    known = [C.tex_int(n_known), '--', C.tex_int(n_known), C.tex_int(n_known), '0']

    age, age_iqr = med(d, 'age')
    days, days_iqr = med(s, 'windows_per_participant', 1 / 24)

    def block(title):
        return rf'\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\'

    rows = [
        block('Participants'),
        ('Participants', ints(s, 'participants')),
        (r'\quad known\textsuperscript{a}', known),
        ('Datasets', ints(s, 'datasets')),
        ('Age (years)', []),
        (r'\quad mean (SD)', mean_sd(d, 'age')),
        (r'\quad median [IQR]', age), ('', age_iqr),
        (r'Female\textsuperscript{b} (\%)', flt(d, 'gender_female_pct', 0)),
        r'\midrule',
        block('Forecast windows (15 h input, next 1 h predicted)'),
        (r'Windows ($10^3$)', ints(s, 'windows', 1e-3)),
        (r'Scored values\textsuperscript{c} ($10^6$)', flt(s, 'measured_targets', 1, 1e-6)),
        ('Predicted days per participant', []),
        (r'\quad mean (SD)', mean_sd(s, 'windows_per_participant', 1 / 24)),
        (r'\quad median [IQR]', days), ('', days_iqr),
        r'\midrule',
        block('Glycemia (measured CGM)'),
        ('Mean CGM (mg/dL)', flt(s, 'mean_cgm', 0)),
        (r'Time $<$70 mg/dL (\%)', flt(s, 'tbr_pct')),
        (r'Time 70--180 mg/dL (\%)', flt(s, 'tir_pct', 0)),
        (r'Time $>$180 mg/dL (\%)', flt(s, 'tar_pct', 0)),
        ('Carb records per day', flt(s, 'meals_per_day')),
    ]
    body = [r if isinstance(r, str) else
            (rf'\multicolumn{{6}}{{@{{}}l}}{{{r[0]}}} \\' if not r[1] else
             f'{r[0]} & ' + ' & '.join(r[1]) + r' \\') for r in rows]
    caption = (
        'Data after preprocessing. '
        r'\textsuperscript{a}Earlier data in the training set. '
        r'\textsuperscript{b}Among participants reporting a gender. '
        r'\textsuperscript{c}Measured targets, 12 per window.')
    lines = [f'% main_tab_data_splits: generated by paper/{C.script_name()}',
             r'\begin{table}[t]', rf'\caption{{{caption}}}', r'\label{tab:main_data_splits}',
             r'\vskip 0.1in', r'\centering', r'\footnotesize', r'\setlength{\tabcolsep}{2.5pt}',
             r'\providecommand{\iqr}[1]{{\scriptsize[#1]}}', r'\providecommand{\sd}[1]{{\scriptsize(#1)}}',
             r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}', r'\toprule',
             r' & & & \multicolumn{3}{c}{Test} \\', r'\cmidrule(l){4-6}',
             r' & Train & Val. & All & Known & Novel \\',
             r'\midrule', *body, r'\bottomrule', r'\end{tabular*}', r'\end{table}', '']
    C._write_float('main_tab_data_splits', '\n'.join(lines))


def supp_tab_datasets_original():
    """Supplementary table: the MetaboNet datasets, with subjects, subjects not on MDI, whether carb
    amounts are recorded, license and subjects used in the benchmark.

    Built from metabonet_datasets.csv (describe_data, computed from the MetaboNet release): carbs are available when at least one row has carbs > 0. OhioT1DM is obtained under
    its own data use agreement and listed separately; SIESTA (5 subjects, no carbs, not used) is
    left out."""
    element = 'supp_tab_datasets_original'
    d = pd.read_csv(C.DATA_DIR / 'metabonet_datasets.csv')
    d = d[(d['dataset'] != 'Total') & ~d['source_file'].isin(DROP)]
    public = d[~d['source_file'].isin(SEPARATE)]
    other = d[d['source_file'].isin(SEPARATE)]
    header = [r'Dataset & Citation & Subjects & Not MDI & Carbs & License & Used \\']
    body = [row(r) for _, r in public.iterrows()]
    body.append(r'\midrule')
    body += [row(r) for _, r in other.iterrows()]
    body.append(r'\midrule')
    tot = d[['subjects', 'not_mdi', 'used_subjects']].sum()
    body.append(f"Total & & {int(tot['subjects'])} & {int(tot['not_mdi'])} & & & "
                f"{int(tot['used_subjects'])} \\\\")
    n_carbs = int(d['carbs_available'].astype(str).eq('True').sum())
    caption = (
        'Datasets of the public MetaboNet release \\citep{wolff2026metabonet} and OhioT1DM, '
        'with the number of subjects. Not MDI: subjects on continuous insulin pump therapy, '
        'i.e., not treated with multiple daily injections (MDI). Carbs: carbohydrate amounts '
        f'are recorded ({n_carbs} of {len(d)} datasets; Shanghai T1DM only gives meal '
        'descriptions, without amounts). Used: subjects in the benchmark (train, validation and '
        'test) after keeping the datasets with carbs, dropping MDI subjects and applying the '
        'sequence, meal and insulin rules. The MetaboNet consolidated dataset is distributed '
        'under a custom license that restricts use to non-commercial research and educational '
        'purposes. Component datasets retain their original licenses: studies hosted by the '
        'Jaeb Center for Health Research are governed by its terms of use (JAEB ToU), OhioT1DM '
        'by its data use agreement (DUA), and the remaining datasets are released under the '
        'Creative Commons Attribution 4.0 International license (CC BY 4.0).')
    C.write_table_float(element, caption, 'llrrclr', header, body, size=r'\footnotesize',
                        tabcolsep='4pt')


ELEMENTS = [describe_data,
            main_tab_data_splits,
            supp_tab_datasets_original]


if __name__ == '__main__':
    C.run(ELEMENTS)
