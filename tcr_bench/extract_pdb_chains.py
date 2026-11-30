#!/usr/bin/env python3
"""Extract per-chain PDB files for every pdb_validation row, named A/B/M/P.

Reads csv/triads_pdb_validation.csv (26 cols, see normalize.py) and uses its
chain-level provenance to pull the right chain out of the right PDB entry:

    Antigen -> peptide_pdb_id -> P
    MHC_str -> mhc_1_pdb_id   -> M      (class I heavy chain; B2M is DROPPED)
    TCRA    -> tcr_1_pdb_id   -> A
    TCRB    -> tcr_2_pdb_id   -> B

Output: data/pdb_validation_chains/pdb_validation_<i>_<A|B|M|P>.pdb, i = 1..197
in CSV row order, plus manifest.csv recording every choice.

THREE THINGS THE CALLER MUST KNOW:

1. `*_segid` is the AUTHOR chain id (PDB column 22), not label_asym_id. Several
   entries hold two copies of the triad in the asymmetric unit (8WTE has
   A,B,H,I,J and C,D,E,F,G); selecting by author id picks the intended copy.

2. ONLY THE 16 COGNATE ROWS ARE REAL COMPLEXES. A non-cognate row's p:MHC and its
   TCR come from DIFFERENT entries -- that is what makes it a negative -- so its
   four chains are a CHIMERA that was never crystallised. Every file carries a
   REMARK stating this, and manifest.csv has a `chimeric` column. Do not treat a
   negative's four files as one observed structure.

3. 49 rows have more than one candidate entry on at least one side. The fixed
   1..197 naming allows one file per chain, so the FIRST candidate in sorted
   order is used; `*_alternatives` in the manifest lists what was not taken.

Only ATOM records are kept (HETATM/water/ligands dropped), altloc ' ' or 'A',
one TER per chain, chain id and segID rewritten to the target letter.

Stdlib only; downloads are cached under data/pdb_raw/.
    python3 tcr_bench/extract_pdb_chains.py
"""
import argparse
import collections
import csv
import os
import sys
import urllib.request

HERE = os.path.dirname(__file__)
SRC = 'csv/triads_pdb_validation.csv'
RAW = 'data/pdb_raw'
OUT = 'data/pdb_validation_chains'
# target letter -> (csv sequence column, provenance column)
MAP = [('P', 'Antigen', 'peptide_pdb_id'),
       ('M', 'MHC_str', 'mhc_1_pdb_id'),
       ('A', 'TCRA', 'tcr_1_pdb_id'),
       ('B', 'TCRB', 'tcr_2_pdb_id')]
AA3to1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V', 'MSE': 'M',
}


def fetch(entry, rawdir):
  """PDB format first; some entries (7Q9B, 8DNT) ship mmCIF only."""
  for ext in ('pdb', 'cif'):
    path = os.path.join(rawdir, entry.upper() + '.' + ext)
    if os.path.exists(path) and os.path.getsize(path) > 0:
      return path
    url = f'https://files.rcsb.org/download/{entry.upper()}.{ext}'
    try:
      with urllib.request.urlopen(url, timeout=180) as r:
        data = r.read()
    except Exception:
      continue
    with open(path, 'wb') as f:
      f.write(data)
    return path
  raise RuntimeError(f'neither .pdb nor .cif available for {entry}')


def _cif_split(line):
  """Tokenise one mmCIF line, honouring single/double quotes."""
  out, i, n = [], 0, len(line)
  while i < n:
    while i < n and line[i].isspace():
      i += 1
    if i >= n:
      break
    if line[i] in ('"', "'"):
      q, i = line[i], i + 1
      start = i
      while i < n and not (line[i] == q and (i + 1 >= n or line[i + 1].isspace())):
        i += 1
      out.append(line[start:i])
      i += 1
    else:
      start = i
      while i < n and not line[i].isspace():
        i += 1
      out.append(line[start:i])
  return out


def _pdb_atom(serial, name, alt, resname, chain, resseq, icode, x, y, z, occ, bf, elem):
  nm = name[:4] if len(name) >= 4 else ' ' + name.ljust(3)
  return (f'ATOM  {serial:5d} {nm}{alt}{resname:>3s} {chain}{resseq:4d}{icode}   '
          f'{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bf:6.2f}          {elem:>2s}')


def pick_chain_cif(path, auth_chain, target):
  cols, rows, inloop, inatoms = [], [], False, False
  with open(path, encoding='utf-8', errors='replace') as f:
    for line in f:
      s = line.strip()
      if s.startswith('_atom_site.'):
        cols.append(s.split('.', 1)[1])
        inloop, inatoms = True, True
        continue
      if inatoms:
        if s.startswith('#') or s.startswith('loop_') or s.startswith('_'):
          inatoms = False
          continue
        if not s or s.startswith(';'):
          continue
        tok = _cif_split(line)
        if len(tok) == len(cols):
          rows.append(dict(zip(cols, tok)))
  idx = {c: i for i, c in enumerate(cols)}
  need = ['group_PDB', 'auth_asym_id', 'label_atom_id', 'label_comp_id',
          'auth_seq_id', 'Cartn_x', 'Cartn_y', 'Cartn_z', 'type_symbol']
  if not rows or any(c not in idx for c in need):
    return [], ''
  out, seq, seen, serial = [], [], set(), 0
  for r in rows:
    if r['group_PDB'] != 'ATOM' or r['auth_asym_id'] != auth_chain:
      continue
    alt = r.get('label_alt_id', '.')
    if alt not in ('.', '?', 'A'):
      continue
    icode = r.get('pdbx_PDB_ins_code', '?')
    icode = ' ' if icode in ('?', '.') else icode
    try:
      resseq = int(r['auth_seq_id'])
    except ValueError:
      continue
    key = (resseq, icode)
    if key not in seen:
      seen.add(key)
      seq.append(AA3to1.get(r['label_comp_id'], 'X'))
    serial += 1
    out.append(_pdb_atom(
        serial, r['label_atom_id'], ' ' if alt in ('.', '?') else alt,
        r['label_comp_id'], target, resseq, icode,
        float(r['Cartn_x']), float(r['Cartn_y']), float(r['Cartn_z']),
        float(r.get('occupancy', '1') or 1), float(r.get('B_iso_or_equiv', '0') or 0),
        r['type_symbol']))
  if out:
    last = out[-1]
    out.append('TER   ' + last[6:21] + target + last[22:72].rstrip())
  return out, ''.join(seq)


def pick_chain(path, auth_chain, target):
  """Return (lines, one-letter-sequence) for one author chain, renamed."""
  out, seq, seen = [], [], set()
  with open(path, encoding='utf-8', errors='replace') as f:
    for line in f:
      if not line.startswith('ATOM'):
        continue
      if line[21] != auth_chain:
        continue
      if line[16] not in (' ', 'A'):
        continue
      key = (line[22:26], line[26])
      if key not in seen:
        seen.add(key)
        seq.append(AA3to1.get(line[17:20].strip(), 'X'))
      rec = line[:21] + target + line[22:]
      if len(rec) >= 77:
        rec = rec[:72] + target.ljust(4) + rec[76:]
      out.append(rec.rstrip('\n'))
  if out:
    last = out[-1]
    out.append('TER   ' + last[6:21] + target + last[22:72].rstrip())
  return out, ''.join(seq)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--src', default=os.path.join(HERE, SRC))
  ap.add_argument('--out', default=os.path.join(HERE, OUT))
  ap.add_argument('--raw', default=os.path.join(HERE, RAW))
  args = ap.parse_args()
  os.makedirs(args.out, exist_ok=True)
  os.makedirs(args.raw, exist_ok=True)

  with open(args.src, newline='') as f:
    rows = list(csv.DictReader(f))
  entries = sorted({tok.split('_')[0] for r in rows for _, _, pc in MAP
                    for tok in r[pc].split(';') if tok})
  print(f'rows {len(rows)}  entries needed {len(entries)}')
  paths, failed = {}, []
  for e in entries:
    try:
      paths[e] = fetch(e, args.raw)
    except Exception as exc:
      failed.append((e, str(exc)[:60]))
  if failed:
    print('DOWNLOAD FAILED:', failed)
    return 1
  print(f'downloaded/cached {len(paths)} entries')

  manifest, nfiles, empty, chimeric, ambiguous = [], 0, [], 0, 0
  for i, r in enumerate(rows, 1):
    chosen, alts, srcs = {}, {}, {}
    for letter, _, pc in MAP:
      toks = [t for t in r[pc].split(';') if t]
      if not toks:
        raise SystemExit(f'row {i}: no {pc}')
      chosen[letter] = toks[0]
      alts[letter] = ';'.join(toks[1:])
      srcs[letter] = toks[0].split('_')[0]
    chim = len(set(srcs.values())) > 1
    amb = any(alts.values())
    chimeric += chim
    ambiguous += amb
    rec = {'index': i, 'job_name': r['job_name'], 'triad_id': r['triad_id'],
           'cognate': r['cognate'], 'Antigen': r['Antigen'], 'HLA': r['HLA'],
           'chimeric': chim, 'ambiguous': amb,
           'pmhc_pdb': r['pdb'], 'tcr_pdb': r['tcr_pdb'],
           'pdb_id_source': r['pdb_id_source'],
           'tcr_pdb_id_source': r['tcr_pdb_id_source']}
    for letter, seqcol, pc in MAP:
      entry, auth = chosen[letter].split('_')
      if paths[entry].endswith('.cif'):
        lines, seq = pick_chain_cif(paths[entry], auth, letter)
      else:
        lines, seq = pick_chain(paths[entry], auth, letter)
      if not lines:
        empty.append((i, letter, chosen[letter]))
      name = f'pdb_validation_{i}_{letter}.pdb'
      head = [
          f'REMARK   1 tcr_bench pdb_validation row {i} of {len(rows)}',
          f'REMARK   1 job_name {r["job_name"]}  triad_id {r["triad_id"]}',
          f'REMARK   1 chain {letter} <- {entry.upper()} author chain {auth}'
          f'  (from {pc})',
          f'REMARK   1 cognate={r["cognate"]}  label y={r["y"]}',
      ]
      if chim:
        head.append('REMARK   2 CHIMERA: p:MHC and TCR come from DIFFERENT entries;')
        head.append(f'REMARK   2 p:MHC={r["pdb"]}  TCR={r["tcr_pdb"]}.'
                    ' This combination was never crystallised.')
      if alts[letter]:
        head.append(f'REMARK   3 other candidates not extracted: {alts[letter]}')
      head.append('REMARK   4 ATOM records only; altloc blank/A; B2M omitted.')
      with open(os.path.join(args.out, name), 'w') as f:
        f.write('\n'.join(head + lines + ['END']) + '\n')
      nfiles += 1
      csvseq = r[seqcol]
      rec[f'{letter}_source'] = chosen[letter]
      rec[f'{letter}_alternatives'] = alts[letter]
      rec[f'{letter}_residues'] = len(seq)
      rec[f'{letter}_seq_in_csv'] = seq in csvseq
    manifest.append(rec)

  with open(os.path.join(args.out, 'manifest.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0]))
    w.writeheader()
    w.writerows(manifest)

  print(f'\nwrote {nfiles} chain files + manifest.csv to {args.out}')
  print(f'  chimeric rows (p:MHC and TCR from different entries): {chimeric}')
  print(f'  rows where a candidate was dropped: {ambiguous}'
        '  (alternatives recorded in manifest)')
  print(f'  empty extractions: {len(empty)} {empty[:5]}')
  for letter, seqcol, _ in MAP:
    ok = sum(1 for m in manifest if m[f'{letter}_seq_in_csv'])
    res = [m[f'{letter}_residues'] for m in manifest]
    print(f'  {letter}: residues {min(res)}-{max(res)}, '
          f'extracted sequence is a substring of the CSV {seqcol}: {ok}/{len(manifest)}')

  ok = (nfiles == len(rows) * 4 and not empty and not failed)
  print(f'\nACCEPTANCE: {"COMPLETE" if ok else "INCOMPLETE"}')
  print(f'  expected {len(rows) * 4} files, got {nfiles}; empty {len(empty)}')
  print('  NOTE: sequence-substring is a diagnostic, not a gate -- crystal'
        ' constructs carry tags/gaps, so a mismatch is expected on some chains.')
  return 0 if ok else 1


if __name__ == '__main__':
  sys.exit(main())
