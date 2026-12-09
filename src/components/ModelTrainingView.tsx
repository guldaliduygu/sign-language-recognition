import React, { useMemo, useRef, useState } from 'react';
import { Download, Play, RotateCcw, Square, CheckCircle2 } from 'lucide-react';
import {
  ALPHABET,
  LandmarkRow,
  parseLandmarksCsv,
  serializeLandmarksCsv,
} from '../lib/landmarks';
import {
  EpochMetrics,
  SignMLPModel,
  TrainResult,
  trainSignMlp,
} from '../lib/mlp';
import { SampleDataset } from './RecognitionView';

interface ModelTrainingViewProps {
  activeModel: SignMLPModel | null;
  isCustomModel: boolean;
  dataset: SampleDataset | null;
  onActivateModel: (model: SignMLPModel) => void;
  onResetOriginalModel: () => void;
}

function SvgMetricChart({
  title,
  history,
  trainKey,
  valKey,
  yMax,
}: {
  title: string;
  history: EpochMetrics[];
  trainKey: 'trLoss' | 'trAcc';
  valKey: 'vaLoss' | 'vaAcc';
  yMax?: number;
}) {
  const w = 420;
  const h = 180;
  const padL = 38;
  const padR = 14;
  const padT = 16;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const maxY = useMemo(() => {
    if (yMax !== undefined) return yMax;
    let m = 0.5;
    for (const item of history) {
      m = Math.max(m, item[trainKey], item[valKey]);
    }
    return Math.ceil(m * 10) / 10;
  }, [history, trainKey, valKey, yMax]);

  const toPath = (key: 'trLoss' | 'vaLoss' | 'trAcc' | 'vaAcc') => {
    if (history.length === 0) return '';
    return history
      .map((item, idx) => {
        const x =
          padL + (history.length === 1 ? plotW / 2 : (idx / (history.length - 1)) * plotW);
        const y = padT + plotH - (Math.min(maxY, item[key]) / maxY) * plotH;
        return `${idx === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  return (
    <div className="rounded-lg border border-[#232a3b] bg-[#0f1219] p-3">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-medium text-[#e8ebf2]">{title}</span>
        <span className="font-mono text-[11px] text-[#8a93a8]">
          Eğitim (mavi) · Doğrulama (yeşil)
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-44 w-full" role="img" aria-label={title}>
        {[0, 0.5, 1].map((frac) => {
          const y = padT + plotH * (1 - frac);
          const val = (maxY * frac).toFixed(trainKey === 'trAcc' ? 2 : 1);
          return (
            <g key={frac}>
              <line
                x1={padL}
                y1={y}
                x2={w - padR}
                y2={y}
                stroke="#232a3b"
                strokeWidth="1"
              />
              <text
                x={padL - 6}
                y={y + 4}
                textAnchor="end"
                fill="#8a93a8"
                fontSize="10"
                fontFamily="IBM Plex Mono, monospace"
              >
                {val}
              </text>
            </g>
          );
        })}

        {history.length > 0 && (
          <>
            <path d={toPath(trainKey)} fill="none" stroke="#38bdf8" strokeWidth="2" />
            <path d={toPath(valKey)} fill="none" stroke="#34d399" strokeWidth="2" />
          </>
        )}
      </svg>
    </div>
  );
}

export const ModelTrainingView: React.FC<ModelTrainingViewProps> = ({
  activeModel,
  isCustomModel,
  dataset,
  onActivateModel,
  onResetOriginalModel,
}) => {
  const [epochs, setEpochs] = useState(25);
  const [training, setTraining] = useState(false);
  const [history, setHistory] = useState<EpochMetrics[]>([]);
  const [result, setResult] = useState<TrainResult | null>(null);
  const [trainError, setTrainError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Image fallback flags
  const [curvesBroken, setCurvesBroken] = useState(false);
  const [cmBroken, setCmBroken] = useState(false);

  // Optional custom CSV builder (port of collect_data.py)
  const [personName, setPersonName] = useState('kullanici');
  const [exportStatus, setExportStatus] = useState<string | null>(null);

  const handleStartTraining = async () => {
    setTraining(true);
    setTrainError(null);
    setHistory([]);
    setResult(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const resp = await fetch('/data/landmarks.csv');
      if (!resp.ok) throw new Error('landmarks.csv dosyası yüklenemedi.');
      const csvText = await resp.text();
      const rows: LandmarkRow[] = parseLandmarksCsv(csvText, 'default');

      const res = await trainSignMlp(
        rows,
        { epochs, batchSize: 32, lr: 1e-3, weightDecay: 1e-4, noiseStd: 0.02, signal: controller.signal },
        (metric) => {
          setHistory((prev) => [...prev, metric]);
        }
      );
      setResult(res);
      setTraining(false);
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Eğitim sırasında hata oluştu.');
      setTraining(false);
    } finally {
      abortRef.current = null;
    }
  };

  const handleStopTraining = () => {
    abortRef.current?.abort();
  };

  const handleDownloadSampleCsv = async () => {
    try {
      const resp = await fetch('/data/landmarks.csv');
      if (!resp.ok) return;
      const csvText = await resp.text();
      const rows = parseLandmarksCsv(csvText, personName || 'default');
      const serialized = serializeLandmarksCsv(rows);
      const blob = new Blob([serialized], { type: 'text/csv;charset=utf-8;' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const safeName = personName.replace(/\W/g, '').toLowerCase() || 'default';
      a.href = url;
      a.download = `landmarks_${safeName}.csv`;
      a.click();
      URL.revokeObjectURL(url);
      setExportStatus(`landmarks_${safeName}.csv indirildi (${rows.length} satır).`);
    } catch {
      setExportStatus('CSV dışa aktarılamadı.');
    }
  };

  const latestEpoch = history[history.length - 1];

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#232a3b] pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#e8ebf2]">
            Model Mimarisi ve Eğitim
          </h1>
          <p className="mt-1 text-sm text-[#8a93a8]">
            Önceden eğitilmiş PyTorch SignMLP ağırlıkları (sign_mlp.pt) doğrudan tarayıcıda çalışır; isterseniz kronolojik %70/15/15 bölme ile yeniden eğitebilirsiniz.
          </p>
        </div>

        {isCustomModel && (
          <button
            type="button"
            onClick={onResetOriginalModel}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#2a3347] bg-[#181d2a] px-3.5 py-2 text-xs font-medium text-[#e8ebf2] whitespace-nowrap transition-colors hover:border-sky-500/50"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Orijinal PyTorch Modeline Dön
          </button>
        )}
      </div>

      {/* 4-Column Metric Strip */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-[#232a3b] bg-[#141923] p-4">
          <div className="text-xs text-[#8a93a8]">Aktif Model</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#e8ebf2]">
            {isCustomModel ? 'Tarayıcı MLP' : 'SignMLP (pt)'}
          </div>
          <div className="mt-1 font-mono text-xs text-[#8a93a8] tabular-nums">
            126 → 128 → 64 → {activeModel?.classes.length ?? 28}
          </div>
        </div>

        <div className="rounded-xl border border-[#232a3b] bg-[#141923] p-4">
          <div className="text-xs text-[#8a93a8]">Veri Seti Örneği</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#e8ebf2] tabular-nums">
            {(dataset?.totalRows ?? 1296).toLocaleString('tr-TR')}
          </div>
          <div className="mt-1 text-xs text-[#8a93a8]">landmarks.csv (hazır)</div>
        </div>

        <div className="rounded-xl border border-[#232a3b] bg-[#141923] p-4">
          <div className="text-xs text-[#8a93a8]">Tanınan Harf Sınıfı</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#e8ebf2] tabular-nums">
            {activeModel?.classes.length ?? 28} / {ALPHABET.length}
          </div>
          <div className="mt-1 text-xs text-[#8a93a8]">TİD Alfabesi</div>
        </div>

        <div className="rounded-xl border border-[#232a3b] bg-[#141923] p-4">
          <div className="text-xs text-[#8a93a8]">Değerlendirme Doğruluğu</div>
          <div className="mt-1 font-mono text-lg font-semibold text-emerald-400 tabular-nums">
            {result ? `%${(result.testAcc * 100).toFixed(1)}` : '%92.1'}
          </div>
          <div className="mt-1 text-xs text-[#8a93a8]">
            {result ? 'Yeni eğitilen test seti' : 'Kayıtlı PyTorch ağırlıkları'}
          </div>
        </div>
      </div>

      {/* Interactive In-Browser Training Panel */}
      <section className="rounded-xl border border-[#232a3b] bg-[#141923] p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#e8ebf2]">
              Tarayıcıda MLP Yeniden Eğitimi
            </h2>
            <p className="mt-0.5 text-xs text-[#8a93a8]">
              Adam (lr=0.001, weight_decay=1e-4) · Gauss gürültüsü (0.02) · kronolojik %70 eğitim / %15 doğrulama / %15 test
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-2 text-xs text-[#cbd5e1]">
              <span>Epoch:</span>
              <select
                value={epochs}
                disabled={training}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="rounded-md border border-[#2a3347] bg-[#0f1219] px-2.5 py-1.5 font-mono text-xs text-[#e8ebf2]"
              >
                <option value={15}>15</option>
                <option value={25}>25</option>
                <option value={50}>50</option>
              </select>
            </label>

            {training ? (
              <button
                type="button"
                onClick={handleStopTraining}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-500/20 px-4 py-2 text-xs font-semibold text-rose-300 whitespace-nowrap transition-colors hover:bg-rose-500/30"
              >
                <Square className="h-3.5 w-3.5" aria-hidden="true" />
                Eğitimi Durdur
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStartTraining}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 whitespace-nowrap transition-colors hover:bg-sky-400"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                Modeli Eğit
              </button>
            )}
          </div>
        </div>

        {trainError && (
          <p className="mt-3 text-xs text-rose-400">{trainError}</p>
        )}

        {(history.length > 0 || result) && (
          <div className="mt-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-xs text-[#cbd5e1] tabular-nums">
              <span>
                Epoch {latestEpoch?.epoch ?? 0}/{epochs} · Eğitim kaybı:{' '}
                {(latestEpoch?.trLoss ?? 0).toFixed(4)} · Doğrulama doğruluğu: %
                {((latestEpoch?.vaAcc ?? 0) * 100).toFixed(1)}
              </span>

              {result && (
                <button
                  type="button"
                  onClick={() => onActivateModel(result.model)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/20 px-3 py-1.5 font-sans text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/30"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Yeni Modeli Canlı Tanımada Kullan (Test %{(result.testAcc * 100).toFixed(1)})
                </button>
              )}
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <SvgMetricChart
                title="Kayıp (Cross-Entropy Loss)"
                history={history}
                trainKey="trLoss"
                valKey="vaLoss"
              />
              <SvgMetricChart
                title="Doğruluk (Accuracy)"
                history={history}
                trainKey="trAcc"
                valKey="vaAcc"
                yMax={1}
              />
            </div>
          </div>
        )}
      </section>

      {/* Authentic Pre-Trained Model Evaluation Artifacts from /models/ */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-[#232a3b] bg-[#141923] p-4">
          <h3 className="text-sm font-semibold text-[#e8ebf2]">
            Eğitim ve Doğrulama Eğrileri (curves.png)
          </h3>
          <p className="mt-0.5 text-xs text-[#8a93a8]">
            Kayıtlı PyTorch model eğitiminden üretilen gerçek loss ve accuracy grafiği.
          </p>
          <div className="mt-3 overflow-hidden rounded-lg border border-[#232a3b] bg-white">
            {curvesBroken ? (
              <div className="flex h-56 items-center justify-center bg-[#0f1219] text-xs text-[#8a93a8]">
                curves.png önizlemesi yüklenemedi
              </div>
            ) : (
              <img
                src="/model/curves.png"
                alt="PyTorch SignMLP eğitim ve doğrulama eğrileri"
                referrerPolicy="no-referrer"
                onError={() => setCurvesBroken(true)}
                className="h-auto w-full object-contain"
              />
            )}
          </div>
        </div>

        <div className="rounded-xl border border-[#232a3b] bg-[#141923] p-4">
          <h3 className="text-sm font-semibold text-[#e8ebf2]">
            Karmaşıklık Matrisi (confusion_matrix.png)
          </h3>
          <p className="mt-0.5 text-xs text-[#8a93a8]">
            28 TİD harf sınıfının test seti üzerindeki tahmin dağılımı.
          </p>
          <div className="mt-3 overflow-hidden rounded-lg border border-[#232a3b] bg-white">
            {cmBroken ? (
              <div className="flex h-56 items-center justify-center bg-[#0f1219] text-xs text-[#8a93a8]">
                confusion_matrix.png önizlemesi yüklenemedi
              </div>
            ) : (
              <img
                src="/model/confusion_matrix.png"
                alt="PyTorch SignMLP 28 sınıf test karmaşıklık matrisi"
                referrerPolicy="no-referrer"
                onError={() => setCmBroken(true)}
                className="max-h-[420px] w-full object-contain"
              />
            )}
          </div>
        </div>
      </section>

      {/* Dataset CSV Export Utility */}
      <section className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#232a3b] bg-[#141923] p-4">
        <div>
          <h3 className="text-sm font-semibold text-[#e8ebf2]">
            Hazır Veri Setini CSV Olarak İndir
          </h3>
          <p className="mt-0.5 text-xs text-[#8a93a8]">
            127 sütunlu (label + 2 el × 21 nokta × 3 eksen) standart landmark formatında dışa aktarır.
          </p>
          {exportStatus && <p className="mt-1 text-xs text-emerald-400">{exportStatus}</p>}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            value={personName}
            onChange={(e) => setPersonName(e.target.value)}
            aria-label="Kişi dosya eki"
            placeholder="Kişi adı (örn. ali)"
            className="w-36 rounded-lg border border-[#2a3347] bg-[#0f1219] px-3 py-2 text-xs text-[#e8ebf2] focus:border-sky-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={handleDownloadSampleCsv}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#2a3347] bg-[#1e2536] px-3.5 py-2 text-xs font-medium text-[#e8ebf2] whitespace-nowrap transition-colors hover:border-sky-500/50"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            CSV İndir
          </button>
        </div>
      </section>
    </div>
  );
};
