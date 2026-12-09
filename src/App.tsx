import React, { useCallback, useEffect, useState } from 'react';
import { Camera, VideoOff } from 'lucide-react';
import { SignMLPJson, SignMLPModel, hydrateModel } from './lib/mlp';
import {
  FALLBACK_TID_WORDS,
  SignBridgeClip,
  TidWordEntry,
  parseAutslDataset,
} from './lib/tidWords';
import { RecognitionView, SampleDataset } from './components/RecognitionView';
import { WordDatasetView } from './components/WordDatasetView';
import { ModelTrainingView } from './components/ModelTrainingView';

type ActiveTab = 'live' | 'words' | 'model';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('live');
  const [originalModel, setOriginalModel] = useState<SignMLPModel | null>(null);
  const [activeModel, setActiveModel] = useState<SignMLPModel | null>(null);
  const [isCustomModel, setIsCustomModel] = useState(false);
  const [dataset, setDataset] = useState<SampleDataset | null>(null);
  const [wordDataset, setWordDataset] = useState<TidWordEntry[]>([...FALLBACK_TID_WORDS]);
  const [wordClips, setWordClips] = useState<Record<string, SignBridgeClip>>({});
  const [loadError, setLoadError] = useState<string | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [text, setText] = useState('');
  const [queuedWord, setQueuedWord] = useState<TidWordEntry | null>(null);
  const [queuedLetter, setQueuedLetter] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [modelResp, sampleResp, autslResp, clipsResp] = await Promise.all([
          fetch('/model/sign_mlp.json'),
          fetch('/data/sample_landmarks.json'),
          fetch('/data/autsl_sign_list.csv'),
          fetch('/data/signbridge_word_clips.json'),
        ]);
        if (!modelResp.ok || !sampleResp.ok) {
          throw new Error('Model veya hazır veri seti dosyaları yüklenemedi.');
        }

        const [modelJson, sampleJson] = (await Promise.all([
          modelResp.json(),
          sampleResp.json(),
        ])) as [SignMLPJson, SampleDataset];

        const autslWords = autslResp.ok
          ? parseAutslDataset(await autslResp.text())
          : [...FALLBACK_TID_WORDS];

        const clipsJson = clipsResp.ok
          ? ((await clipsResp.json()) as Record<string, SignBridgeClip>)
          : {};

        if (cancelled) return;
        const hydrated = hydrateModel(modelJson);
        setOriginalModel(hydrated);
        setActiveModel(hydrated);
        setDataset(sampleJson);
        setWordDataset(autslWords);
        setWordClips(clipsJson);
      } catch (err) {
        if (!cancelled) {
          setLoadError(
            err instanceof Error ? err.message : 'Uygulama verileri yüklenirken hata oluştu.'
          );
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, []);

  const handlePrimaryCameraAction = () => {
    if (activeTab !== 'live') {
      setActiveTab('live');
      setCameraActive(true);
    } else {
      setCameraActive((prev) => !prev);
    }
  };

  const handleTestWordLive = useCallback((entry: TidWordEntry) => {
    setQueuedLetter(null);
    setQueuedWord(entry);
    setActiveTab('live');
  }, []);

  const handleTestLetterLive = useCallback((letter: string) => {
    setQueuedWord(null);
    setQueuedLetter(letter);
    setActiveTab('live');
  }, []);

  const handleInsertWord = useCallback((word: string) => {
    setText((prev) => {
      const prefix = prev && !prev.endsWith(' ') ? ' ' : '';
      return `${prev}${prefix}${word} `;
    });
    setActiveTab('live');
  }, []);

  const handleConsumeQueue = useCallback(() => {
    setQueuedWord(null);
    setQueuedLetter(null);
  }, []);

  const handleActivateCustomModel = useCallback((nextModel: SignMLPModel) => {
    setActiveModel(nextModel);
    setIsCustomModel(true);
    setActiveTab('live');
  }, []);

  const handleResetOriginalModel = useCallback(() => {
    if (originalModel) {
      setActiveModel(originalModel);
      setIsCustomModel(false);
    }
  }, [originalModel]);

  return (
    <div className="min-h-screen bg-[#0f1219] text-[#e8ebf2]">
      {/* Strict 3-Zone Top Bar Contract on desktop; non-clipping compact nav row on mobile */}
      <header className="sticky top-0 z-20 border-b border-[#232a3b] bg-[#0f1219]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1280px] items-center justify-between gap-4 px-4 py-3 sm:px-6 md:gap-8">
          <a
            href="#live"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('live');
            }}
            className="text-base font-bold tracking-tight text-[#e8ebf2] whitespace-nowrap shrink-0"
          >
            TİD Tanıma
          </a>

          <nav aria-label="Ana menü" className="hidden items-center gap-6 text-sm font-medium md:flex">
            {(
              [
                { id: 'live', label: 'Canlı Tanıma' },
                { id: 'words', label: 'Kelime Veri Seti' },
                { id: 'model', label: 'Model ve Eğitim' },
              ] as const
            ).map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`border-b-2 py-1 text-sm whitespace-nowrap shrink-0 transition-colors ${
                    active
                      ? 'border-sky-400 text-[#e8ebf2]'
                      : 'border-transparent text-[#8a93a8] hover:text-[#e8ebf2]'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={handlePrimaryCameraAction}
              className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold whitespace-nowrap shrink-0 transition-colors sm:px-4 ${
                cameraActive && activeTab === 'live'
                  ? 'bg-rose-500/20 text-rose-300 hover:bg-rose-500/30'
                  : 'bg-sky-500 text-slate-950 hover:bg-sky-400'
              }`}
            >
              {cameraActive && activeTab === 'live' ? (
                <>
                  <VideoOff className="h-3.5 w-3.5" aria-hidden="true" />
                  Kamerayı Durdur
                </>
              ) : (
                <>
                  <Camera className="h-3.5 w-3.5" aria-hidden="true" />
                  Kamerayı Başlat
                </>
              )}
            </button>
          </div>
        </div>

        <nav
          aria-label="Mobil menü"
          className="flex items-center justify-around border-t border-[#1e2536] px-2 py-1.5 md:hidden"
        >
          {(
            [
              { id: 'live', label: 'Canlı Tanıma' },
              { id: 'words', label: 'Kelime Veri Seti' },
              { id: 'model', label: 'Model ve Eğitim' },
            ] as const
          ).map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`border-b-2 px-2 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
                  active
                    ? 'border-sky-400 text-[#e8ebf2]'
                    : 'border-transparent text-[#8a93a8]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="mx-auto max-w-[1280px] px-4 py-6 sm:px-6">
        {loadError ? (
          <div
            role="alert"
            className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-6 text-sm text-rose-200"
          >
            {loadError}
          </div>
        ) : !activeModel || !dataset ? (
          <div className="flex min-h-[360px] items-center justify-center rounded-xl border border-[#232a3b] bg-[#141923] text-sm text-[#8a93a8]">
            Türk İşaret Dili modeli ve açık kaynak veri setleri yükleniyor...
          </div>
        ) : activeTab === 'live' ? (
          <RecognitionView
            model={activeModel}
            dataset={dataset}
            wordDataset={wordDataset}
            wordClips={wordClips}
            cameraActive={cameraActive}
            onCameraToggle={setCameraActive}
            text={text}
            onTextChange={setText}
            queuedWord={queuedWord}
            queuedLetter={queuedLetter}
            onConsumeQueue={handleConsumeQueue}
            onOpenWordDataset={() => setActiveTab('words')}
          />
        ) : activeTab === 'words' ? (
          <WordDatasetView
            dataset={dataset}
            wordDataset={wordDataset}
            onTestWordLive={handleTestWordLive}
            onTestLetterLive={handleTestLetterLive}
            onInsertWord={handleInsertWord}
          />
        ) : (
          <ModelTrainingView
            activeModel={activeModel}
            isCustomModel={isCustomModel}
            dataset={dataset}
            onActivateModel={handleActivateCustomModel}
            onResetOriginalModel={handleResetOriginalModel}
          />
        )}
      </main>
    </div>
  );
}
