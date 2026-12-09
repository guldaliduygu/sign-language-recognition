import React, { useMemo, useState } from 'react';
import { Play, Plus, Search } from 'lucide-react';
import {
  TID_WORD_CATEGORIES,
  TidWordCategory,
  TidWordEntry,
} from '../lib/tidWords';
import { SampleDataset } from './RecognitionView';

interface WordDatasetViewProps {
  dataset: SampleDataset | null;
  wordDataset: TidWordEntry[];
  onTestWordLive: (entry: TidWordEntry) => void;
  onTestLetterLive: (letter: string) => void;
  onInsertWord: (word: string) => void;
}

type SourceFilter = 'all' | 'motion' | 'live' | 'autsl';

const PAGE_SIZE = 36;

export const WordDatasetView: React.FC<WordDatasetViewProps> = ({
  dataset,
  wordDataset,
  onTestWordLive,
  onTestLetterLive,
  onInsertWord,
}) => {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<'Tümü' | TidWordCategory>('Tümü');
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all');
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE);

  const stats = useMemo(() => {
    const motionCount = wordDataset.filter((w) => w.hasMotionClip).length;
    const liveCount = wordDataset.filter((w) => Boolean(w.liveGestureId)).length;
    const autslCount = wordDataset.filter((w) => w.autslClassId !== null).length;
    return { motionCount, liveCount, autslCount };
  }, [wordDataset]);

  const filteredWords = useMemo(() => {
    const q = query.trim().toLocaleLowerCase('tr-TR');
    return wordDataset.filter((item) => {
      if (category !== 'Tümü' && item.category !== category) return false;
      if (sourceFilter === 'motion' && !item.hasMotionClip) return false;
      if (sourceFilter === 'live' && !item.liveGestureId) return false;
      if (sourceFilter === 'autsl' && item.autslClassId === null) return false;
      if (!q) return true;
      return (
        item.word.toLocaleLowerCase('tr-TR').includes(q) ||
        item.english.toLowerCase().includes(q) ||
        item.signDescription.toLocaleLowerCase('tr-TR').includes(q) ||
        item.category.toLocaleLowerCase('tr-TR').includes(q)
      );
    });
  }, [wordDataset, query, category, sourceFilter]);

  const shownWords = filteredWords.slice(0, visibleCount);
  const hasMore = filteredWords.length > visibleCount;

  return (
    <div className="space-y-8">
      {/* Header & Open-Source Dataset Attribution */}
      <div className="border-b border-[#232a3b] pb-5">
        <h1 className="text-xl font-semibold tracking-tight text-[#e8ebf2]">
          Açık Kaynak Türk İşaret Dili Kelime Veri Seti
        </h1>
        <p className="mt-1.5 text-sm text-[#8a93a8]">
          AUTSL (Ankara Üniversitesi · {stats.autslCount} sınıf) · Açık Kaynak TİD Hareket Kayıtları ({stats.motionCount} gerçek MediaPipe sekansı) ·{' '}
          {stats.liveCount} doğrudan canlı kamera hareketi ·{' '}
          {dataset ? `${dataset.totalRows.toLocaleString('tr-TR')} alfabe örneği` : ''}
        </p>

        {/* Search + Source Filter */}
        <div className="mt-4 flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="relative w-full lg:max-w-sm">
            <Search
              className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#64748b]"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setVisibleCount(PAGE_SIZE);
              }}
              placeholder="Türkçe veya İngilizce kelime ara (örn. MERHABA, doctor)..."
              aria-label="Kelime ara"
              className="w-full rounded-lg border border-[#232a3b] bg-[#141923] py-2 pr-3 pl-9 text-sm text-[#e8ebf2] placeholder:text-[#64748b] focus:border-sky-500 focus:outline-none"
            />
          </div>

          <div
            role="group"
            aria-label="Veri seti kaynağı"
            className="flex flex-wrap items-center gap-1 rounded-lg border border-[#232a3b] bg-[#141923] p-1"
          >
            {(
              [
                { id: 'all', label: `Tümü (${wordDataset.length})` },
                { id: 'motion', label: `TİD Hareket (${stats.motionCount})` },
                { id: 'live', label: `Canlı Kamera (${stats.liveCount})` },
                { id: 'autsl', label: `AUTSL (${stats.autslCount})` },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => {
                  setSourceFilter(opt.id);
                  setVisibleCount(PAGE_SIZE);
                }}
                className={`rounded-md px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                  sourceFilter === opt.id
                    ? 'bg-sky-500/20 text-sky-300'
                    : 'text-[#8a93a8] hover:text-[#e8ebf2]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Category Tabs */}
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setCategory('Tümü');
              setVisibleCount(PAGE_SIZE);
            }}
            className={`rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
              category === 'Tümü'
                ? 'bg-[#252c3f] text-[#e8ebf2]'
                : 'text-[#8a93a8] hover:text-[#e8ebf2]'
            }`}
          >
            Tüm Kategoriler
          </button>
          {TID_WORD_CATEGORIES.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => {
                setCategory(cat);
                setVisibleCount(PAGE_SIZE);
              }}
              className={`rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
                category === cat
                  ? 'bg-[#252c3f] text-[#e8ebf2]'
                  : 'text-[#8a93a8] hover:text-[#e8ebf2]'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      {/* Word Grid */}
      {filteredWords.length === 0 ? (
        <div className="rounded-xl border border-[#232a3b] bg-[#141923] p-8 text-center">
          <p className="text-sm text-[#cbd5e1]">Aramanızla eşleşen TİD kelimesi bulunamadı.</p>
          <button
            type="button"
            onClick={() => {
              setQuery('');
              setCategory('Tümü');
              setSourceFilter('all');
              setVisibleCount(PAGE_SIZE);
            }}
            className="mt-3 text-xs font-medium text-sky-400 hover:text-sky-300"
          >
            Filtreleri sıfırla
          </button>
        </div>
      ) : (
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {shownWords.map((entry) => (
              <article
                key={entry.id}
                className="flex flex-col justify-between rounded-xl border border-[#232a3b] bg-[#141923] p-4 transition-colors hover:border-[#334155]"
              >
                <div>
                  <div className="flex items-baseline justify-between gap-3">
                    <h2 className="text-base font-semibold tracking-tight text-[#e8ebf2]">
                      {entry.word}
                    </h2>
                    <span className="font-mono text-xs text-[#8a93a8] tabular-nums">
                      {entry.autslClassId !== null ? `AUTSL #${entry.autslClassId}` : 'TİD Hareket'}
                    </span>
                  </div>

                  {/* Clean inline metadata (Zero-Pill Discipline) */}
                  <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-[#8a93a8]">
                    <span>{entry.english}</span>
                    <span aria-hidden="true">·</span>
                    <span>{entry.hands}</span>
                    <span aria-hidden="true">·</span>
                    <span>{entry.category}</span>
                    {entry.hasMotionClip && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-sky-400">Gerçek hareket kaydı</span>
                      </>
                    )}
                    {entry.liveGestureId && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-emerald-400">Canlı kamera</span>
                      </>
                    )}
                  </div>

                  <p className="mt-2.5 text-xs leading-relaxed text-[#cbd5e1]">
                    {entry.signDescription}
                  </p>
                </div>

                <div className="mt-4 flex items-center gap-2 border-t border-[#232a3b] pt-3">
                  <button
                    type="button"
                    onClick={() => onTestWordLive(entry)}
                    className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-sky-500/15 px-3 py-2 text-xs font-medium text-sky-300 whitespace-nowrap transition-colors hover:bg-sky-500/25"
                  >
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    {entry.hasMotionClip ? 'Hareketi Oynat' : 'İşareti Canlandır'}
                  </button>
                  <button
                    type="button"
                    onClick={() => onInsertWord(entry.word)}
                    aria-label={`${entry.word} kelimesini metne ekle`}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#2a3347] bg-[#181d2a] px-3 py-2 text-xs font-medium text-[#cbd5e1] whitespace-nowrap transition-colors hover:border-[#3b4661] hover:text-white"
                  >
                    <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                    Metne Ekle
                  </button>
                </div>
              </article>
            ))}
          </div>

          {hasMore && (
            <div className="flex justify-center">
              <button
                type="button"
                onClick={() => setVisibleCount((c) => c + PAGE_SIZE)}
                className="rounded-lg border border-[#2a3347] bg-[#141923] px-5 py-2.5 text-xs font-medium text-[#e8ebf2] transition-colors hover:border-sky-500/50 hover:bg-[#1a2232]"
              >
                Daha Fazla Göster ({shownWords.length} / {filteredWords.length})
              </button>
            </div>
          )}
        </div>
      )}

      {/* User's Alphabet Dataset Reference (landmarks.csv) */}
      {dataset && (
        <section className="space-y-4 border-t border-[#232a3b] pt-6">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[#e8ebf2]">
                Kendi TİD Alfabe Veri Setiniz (landmarks.csv)
              </h2>
              <p className="mt-0.5 text-xs text-[#8a93a8]">
                Herhangi bir harfe tıklayarak titremesiz sabit el iskeletini Canlı Tanıma ekranında test edebilirsiniz.
              </p>
            </div>
            <span className="font-mono text-xs text-[#8a93a8] tabular-nums">
              Toplam {dataset.totalRows.toLocaleString('tr-TR')} örnek
            </span>
          </div>

          <div className="grid grid-cols-4 gap-2 sm:grid-cols-7 lg:grid-cols-14">
            {dataset.classes.map((letter) => (
              <button
                key={letter}
                type="button"
                onClick={() => onTestLetterLive(letter)}
                className="flex flex-col items-center justify-center rounded-lg border border-[#232a3b] bg-[#141923] px-2 py-2.5 text-center transition-colors hover:border-sky-500/60 hover:bg-[#1a2232]"
              >
                <span className="font-mono text-base font-semibold text-[#e8ebf2]">
                  {letter}
                </span>
                <span className="mt-0.5 font-mono text-[11px] text-[#8a93a8] tabular-nums">
                  {dataset.counts[letter] ?? 0} örnek
                </span>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
};
