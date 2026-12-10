import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ecg_ble/src/core/ecg_protocol.dart';
import 'package:ecg_ble/src/interpret/cardiologist_reader.dart';
import 'package:ecg_ble/src/interpret/segment_builder.dart';
import 'package:flutter_test/flutter_test.dart';

/// Lead-set bench for the training-free cardiologist reader (paper study).
///
/// BENCH_DIR   folder of CSVs (sample,I,II,...,V6 in microvolts) + a labels file
/// BENCH_KIND  ludb | ptbxl   (selects file names and label file)
/// BENCH_OUT   output JSON-lines file (one line per record x lead set)
/// BENCH_NOTCH mains frequency (50 for both German/Russian databases)
/// BENCH_LIMIT optional max records (smoke test)
///
/// Whenever leads I and II are present all six limb leads are supplied, because
/// a device that records I and II derives III, aVR, aVL and aVF for free.
const _limb = [Lead.i, Lead.ii, Lead.iii, Lead.avr, Lead.avl, Lead.avf];
final Map<String, List<Lead>> leadSets = {
  '12': [..._limb, Lead.v1, Lead.v2, Lead.v3, Lead.v4, Lead.v5, Lead.v6],
  'I_II_V2_V5': [..._limb, Lead.v2, Lead.v5],
  'I_II_V2_V6': [..._limb, Lead.v2, Lead.v6],
  'I_II_V2': [..._limb, Lead.v2],
  'I_II_V1': [..._limb, Lead.v1],
  'I_II_V1_dev': [..._limb, Lead.v1],
  'chest6': [Lead.v1, Lead.v2, Lead.v3, Lead.v4, Lead.v5, Lead.v6],
  'I_II': _limb,
  'I_V2': [Lead.i, Lead.v2],
  'II': [Lead.ii],
  'I': [Lead.i],
};

void main() {
  final dir = Platform.environment['BENCH_DIR'];
  test('lead-set bench', timeout: Timeout.none, skip: dir == null ? 'bench only: set BENCH_DIR' : null, () async {
    final kind = Platform.environment['BENCH_KIND'] ?? 'ptbxl';
    final notch = double.tryParse(Platform.environment['BENCH_NOTCH'] ?? '50') ?? 50;
    final limit = int.tryParse(Platform.environment['BENCH_LIMIT'] ?? '') ?? 1 << 30;
    final labels = jsonDecode(File('$dir/${kind == 'ludb' ? 'truth' : 'labels'}.json').readAsStringSync()) as Map<String, dynamic>;
    // Resumable: records already holding every lead set are skipped; output is
    // appended and flushed after each record, so a sleep or crash loses nothing.
    final outFile = File(Platform.environment['BENCH_OUT'] ?? '$dir/bench.jsonl');
    final done = <String, Set<String>>{};
    if (outFile.existsSync()) {
      for (final l in outFile.readAsLinesSync()) {
        try {
          final r = jsonDecode(l) as Map<String, dynamic>;
          done.putIfAbsent(r['id'] as String, () => {}).add(r['set'] as String);
        } catch (_) {}
      }
    }
    // Optional patch impairments, measured on the real patch with an ECG simulator:
    // BENCH_NOISE=patch_noise.json ({lead: [uV at 500 Hz]}), BENCH_NOISE_SCALE (default 1),
    // BENCH_DROP=p drops whole 16-sample blocks (one 12-lead BLE packet = 8 frames at
    // 250 Hz) from all leads at once, and the reader is given the effective rate, as
    // the app does. BENCH_SETS=a,b limits the lead sets.
    final noisePath = Platform.environment['BENCH_NOISE'];
    final noiseScale = double.tryParse(Platform.environment['BENCH_NOISE_SCALE'] ?? '1') ?? 1;
    final noise = noisePath == null
        ? null
        : (jsonDecode(File(noisePath).readAsStringSync()) as Map<String, dynamic>)
            .map((k, v) => MapEntry(k, (v as List).map((e) => (e as num).toDouble()).toList()));
    final drop = double.tryParse(Platform.environment['BENCH_DROP'] ?? '') ?? 0;
    final onlySets = Platform.environment['BENCH_SETS']?.split(',').toSet();
    final sets = {for (final e in leadSets.entries) if (onlySets == null || onlySets.contains(e.key)) e.key: e.value};
    final out = outFile.openWrite(mode: FileMode.append);
    var n = 0;
    final sw = Stopwatch()..start();
    // BENCH_SHARD=i/n runs every n-th record starting at i (parallel processes).
    final shard = (Platform.environment['BENCH_SHARD'] ?? '0/1').split('/').map(int.parse).toList();
    var idx = -1;
    for (final id in labels.keys) {
      idx++;
      if (idx % shard[1] != shard[0]) continue;
      if (n >= limit) break;
      if ((done[id]?.length ?? 0) >= sets.length) continue;
      final meta = labels[id] as Map<String, dynamic>;
      final file = kind == 'ludb' ? '$dir/ludb_${id.padLeft(3, '0')}.csv' : '$dir/ptbxl_${id.padLeft(5, '0')}.csv';
      if (!File(file).existsSync()) continue;
      final rows = File(file).readAsLinesSync().where((l) => l.isNotEmpty && !l.startsWith('#')).toList();
      final cols = rows.first.split(',');
      final data = <Lead, List<double>>{for (var c = 1; c < cols.length; c++) Lead.fromLabel(cols[c])!: []};
      for (var i = 1; i < rows.length; i++) {
        final p = rows[i].split(',');
        for (var c = 1; c < cols.length; c++) {
          data[Lead.fromLabel(cols[c])!]!.add(double.parse(p[c]));
        }
      }
      var fs = kind == 'ludb' ? (meta['fs'] as num).toDouble() : 500.0;
      final seed = int.tryParse(id) ?? id.hashCode;
      if (noise != null) {
        // One time offset for all limb leads keeps III = II - I etc. consistent;
        // chest leads without their own noise use V1's at other offsets.
        const limb = {'I', 'II', 'III', 'aVR', 'aVL', 'aVF'};
        final base = noise['II']!.length;
        final off0 = (seed * 7919) % base;
        var k = 0;
        for (final l in data.keys) {
          k++;
          final src = noise[l.label] ?? noise['V1'] ?? noise['II']!;
          final off = limb.contains(l.label) ? off0 % src.length : (seed * 7919 + k * 104729) % src.length;
          final x = data[l]!;
          for (var i = 0; i < x.length; i++) {
            x[i] += noiseScale * src[(off + i) % src.length];
          }
        }
      }
      if (drop > 0) {
        final rnd = math.Random(seed);
        final n0 = data.values.first.length;
        final keep = <int>[];
        for (var b = 0; b < n0; b += 16) {
          if (rnd.nextDouble() >= drop) {
            for (var i = b; i < math.min(b + 16, n0); i++) {
              keep.add(i);
            }
          }
        }
        for (final l in data.keys.toList()) {
          final x = data[l]!;
          data[l] = [for (final i in keep) x[i]];
        }
        fs = fs * keep.length / n0; // what the app estimates from packet arrivals
      }
      // Sampling-chain test: BENCH_FS250=1 halves the rate (3-tap low-pass first);
      // BENCH_SKIP8=1 then replaces every 8th sample by the mean of its neighbours,
      // which is what firmware v2 + decoder do in every mode.
      if (Platform.environment['BENCH_FS250'] == '1') {
        for (final l in data.keys.toList()) {
          final x = data[l]!;
          final y = <double>[for (var i = 0; i < x.length; i += 2)
            0.25 * x[math.max(0, i - 1)] + 0.5 * x[i] + 0.25 * x[math.min(x.length - 1, i + 1)]];
          if (Platform.environment['BENCH_SKIP8'] == '1') {
            for (var i = 7; i + 1 < y.length; i += 8) { y[i] = (y[i - 1] + y[i + 1]) / 2; }
          }
          data[l] = y;
        }
        fs = fs / 2;
      }
      final age = meta['age'] is num ? (meta['age'] as num).round() : null;
      for (final e in sets.entries) {
        if (done[id]?.contains(e.key) ?? false) continue;
        final leads = e.value;
        final mode = leads.length == 1 ? EcgMode.oneLead : e.key == 'I_II_V1_dev' ? EcgMode.threeLead : EcgMode.twelveLead;
        final rec = <String, Object?>{'id': id, 'set': e.key};
        try {
          final seg = SegmentBuilder.fromRaw(
            mode: mode,
            raw: {for (final l in leads) l: Float32List.fromList(data[l]!)},
            fs: fs,
            microvoltsPerCount: 1,
            started: DateTime(2026),
            patient: {if (age != null && age < 120) 'age': age, 'sex': meta['sex'] == 'F' ? 'Female' : 'Male'},
            filter: SegmentBuilder.diagnosticFilter(notch),
          );
          final r = CardiologistReader.read(seg);
          final f = r.features;
          rec.addAll({
            'overall': r.overall.name,
            'overallMu': r.overallMu,
            'sev': {for (final s in r.severityMax.entries) s.key.name: s.value},
            'rhythm': r.rhythm?.name,
            'rhythmMu': r.rhythm?.mu,
            'dx': [
              for (final d in r.candidates)
                if (d.mu >= 0.2) {'name': d.name, 'mu': double.parse(d.mu.toStringAsFixed(3)), 'sev': d.severity.name},
            ],
            'hr': f.heartRate,
            'pr': f.prMs,
            'qrs': f.qrsMs,
            'qt': f.qtMs,
            'qtc': f.qtcMs,
            'axis': f.axisDeg,
            'beats': f.beatCount,
          });
        } catch (err) {
          rec['error'] = err.toString();
        }
        out.writeln(jsonEncode(rec));
      }
      await out.flush();
      n++;
      if (n % 100 == 0) {
        // ignore: avoid_print
        print('$n records, ${sw.elapsed.inSeconds} s');
      }
    }
    await out.flush();
    await out.close();
    // ignore: avoid_print
    print('done $n records in ${sw.elapsed.inSeconds} s');
  });
}
