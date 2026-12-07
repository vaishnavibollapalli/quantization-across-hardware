"""Offline smoke tests for committed measured benchmark results.

No model download, inference run, GPU, pandas, or network access required.
"""
import csv
import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'mac_m2'


def rows(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def close(a, b, rel=0.025, abs_tol=0.02):
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_tol)


class ArtifactTests(unittest.TestCase):
    def test_all_raw_benchmarks_present_and_valid(self):
        cpu = RESULTS / 'cpu_gpu_comparison'
        context = RESULTS / 'context_sweep'
        cache = RESULTS / 'kv_cache_sweep'
        self.assertEqual(len(list(cpu.glob('q[48]_*.csv'))), 4)
        self.assertEqual(len(list(context.glob('Q*_pp*_tg*.csv'))), 12)
        self.assertEqual(len(list(cache.glob('kv_*.csv'))), 6)
        for filename in [*cpu.glob('q[48]_*.csv'), *context.glob('Q*_pp*_tg*.csv'), *cache.glob('kv_*.csv')]:
            data = rows(filename)
            self.assertTrue(data, f'{filename}: missing data')
            for row in data:
                for field in ('avg_ts', 'stddev_ts', 'avg_ns', 'n_threads'):
                    self.assertIn(field, row, f'{filename}: missing {field}')
                self.assertTrue(math.isfinite(float(row['avg_ts'])))
                self.assertGreater(float(row['avg_ts']), 0)
                self.assertGreater(float(row['avg_ns']), 0)
                self.assertEqual(int(row['n_threads']), 4)

    def test_cpu_gpu_summary_has_observed_speedups(self):
        data = rows(RESULTS / 'cpu_gpu_comparison' / 'summary.csv')
        self.assertEqual(len(data), 8)
        index = {(r['quantization'], r['backend'], r['phase']):float(r['mean_tokens_per_sec']) for r in data}
        self.assertTrue(close(index['Q4','GPU','Prefill'] / index['Q4','CPU','Prefill'], 17.31, rel=0.002))
        self.assertTrue(close(index['Q4','GPU','Decode'] / index['Q4','CPU','Decode'], 2.05, rel=0.002))
        q4 = float(next(r['model_size_bytes'] for r in data if r['quantization']=='Q4'))
        q8 = float(next(r['model_size_bytes'] for r in data if r['quantization']=='Q8'))
        self.assertTrue(close((1-q4/q8)*100, 41.34, rel=0.002))

    def test_context_latency_claim(self):
        data = rows(RESULTS / 'context_sweep' / 'speedups.csv')
        self.assertEqual(len(data), 6)
        for row in data:
            self.assertLess(float(row['Q4_K_M']), float(row['Q8_0']))
            self.assertGreater(float(row['q4_speedup']), 1)

    def test_kv_memory_from_actual_logs(self):
        d = RESULTS / 'kv_cache_sweep'
        summary = rows(d / 'summary.csv')
        self.assertEqual(len(summary), 6)
        for row in summary:
            file = d / f"kv_{row['kv_cache']}_pp{row['prompt_tokens']}_tg{row['generation_tokens']}.log"
            log = file.read_text(encoding='utf-8')
            found = re.search(r'MTL0 KV buffer size\s*=\s*([\d.]+)\s*MiB',log)
            self.assertIsNotNone(found, str(file))
            self.assertTrue(close(found.group(1),row['kv_memory_mib'],rel=0.0,abs_tol=.001))
            self.assertRegex(log,r'offloaded\s+37/37\s+layers to GPU')
        long = {r['kv_cache']: r for r in summary if r['prompt_tokens']=='2048'}
        f16 = float(long['f16']['kv_memory_mib'])
        self.assertTrue(close((1-float(long['q8_0']['kv_memory_mib'])/f16)*100, 46.88,rel=.002))
        self.assertTrue(close((1-float(long['q4_0']['kv_memory_mib'])/f16)*100, 71.88,rel=.002))

    def test_figures_and_readme_images(self):
        count = sum(len(list((RESULTS / name / 'figures').glob('*.png'))) for name in ['cpu_gpu_comparison','context_sweep','kv_cache_sweep'])
        self.assertEqual(count, 12)
        readme=(ROOT/'README.md').read_text(encoding='utf-8')
        for link in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',readme):
            self.assertTrue((ROOT/link).is_file(),f'Missing README image: {link}')
        self.assertIn('| Xiaomi Redmi 9 | MediaTek Helio G80 | 6 GB | ARM CPU |',readme)
        self.assertIn('observed',readme.lower())
        self.assertTrue((ROOT/'docs/legacy_project_readme.md').is_file())

if __name__ == '__main__':
    unittest.main()
