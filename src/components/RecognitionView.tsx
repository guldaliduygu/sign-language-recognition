import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Copy,
  Check,
  Delete,
  Eraser,
  Play,
  Square,
  Volume2,
  Space,
  VideoOff,
  Sparkles,
  Hand,
} from 'lucide-react';
import {
  DetectedHand,
  extractFeatures,
  parseFeaturesToHands,
} from '../lib/landmarks';
import {
  SignMLPModel,
  TopPrediction,
  forwardSoftmax,
  predictLetterProbs,
  topKPredictions,
} from '../lib/mlp';
import { CONF_THRESHOLD, Smoother } from '../lib/smoother';
import {
  SignBridgeClip,
  TidWordEntry,
  extractRecognizedWords,
  matchWordSuggestions,
} from '../lib/tidWords';
import { WordGestureTracker } from '../lib/wordGesture';
import {
  lerpHands,
  renderCameraFrame,
  renderDatasetFrame,
  renderMotionClipFrame,
} from '../lib/handCanvas';
import { detectHandsOnVideo, getHandLandmarker } from '../lib/mediapipeClient';

export interface SampleDataset {
  totalRows: number;
  counts: Record<string, number>;
  classes: string[];
  samples: Record<string, number[][]>;
}

export type RecognitionMode = 'letter' | 'word';
export type InputSource = 'dataset' | 'camera';

interface RecognitionViewProps {
  model: SignMLPModel | null;
  dataset: SampleDataset | null;
  wordDataset: TidWordEntry[];
  wordClips: Record<string, SignBridgeClip>;
  cameraActive: boolean;
  onCameraToggle: (active: boolean) => void;
  text: string;
  onTextChange: (nextText: string) => void;
  queuedWord: TidWordEntry | null;
  queuedLetter: string | null;
  onConsumeQueue: () => void;
  onOpenWordDataset: () => void;
}

interface LiveDisplayState {
  hasHand: boolean;
  nHands: number;
  handLabels: string[];
  recognizedDisplay: string | null;
  conf: number;
  top3: TopPrediction[];
  hold: number;
  matchedWord: TidWordEntry | null;
}

const INITIAL_DISPLAY: LiveDisplayState = {
  hasHand: false,
  nHands: 0,
  handLabels: [],
  recognizedDisplay: null,
  conf: 0,
  top3: [],
  hold: 0,
  matchedWord: null,
};

// All 11 have authentic open-source Turkish Sign Language (TİD) MediaPipe motion clips
const QUICK_WORDS = [
  'MERHABA',
  'EVET',
  'HAYIR',
  'LÜTFEN',
  'TEŞEKKÜR',
  'YARDIM',
  'TAMAM',
  'SU',
  'NASILSIN',
  'İYİYİM',
  'KENDİNE İYİ BAK',
];

function interpolateMotionFrame(frames: number[][], floatIndex: number): number[] {
  const n = frames.length;
  if (n === 0) return [];
  if (n === 1) return frames[0];
  const i0 = Math.floor(floatIndex) % n;
  const i1 = (i0 + 1) % n;
  const t = floatIndex - Math.floor(floatIndex);
  const f0 = frames[i0];
  const f1 = frames[i1];
  const out = new Array<number>(f0.length);
  for (let i = 0; i < f0.length; i++) {
    // Avoid interpolating across zeroed (missing) hand slots
    if (Math.abs(f0[i]) < 1e-5 || Math.abs(f1[i]) < 1e-5) {
      out[i] = f0[i];
    } else {
      out[i] = f0[i] + (f1[i] - f0[i]) * t;
    }
  }
  return out;
}

export const RecognitionView: React.FC<RecognitionViewProps> = ({
  model,
  dataset,
  wordDataset,
  wordClips,
  cameraActive,
  onCameraToggle,
  text,
  onTextChange,
  queuedWord,
  queuedLetter,
  onConsumeQueue,
  onOpenWordDataset,
}) => {
  const [mode, setMode] = useState<RecognitionMode>('letter');
  const [source, setSource] = useState<InputSource>('dataset');
  const [showLandmarks, setShowLandmarks] = useState(true);
  const [swapHands, setSwapHands] = useState(false);
  const [showDebug, setShowDebug] = useState(false);

  // Dataset playback state
  const [activeLetter, setActiveLetter] = useState<string>('A');
  const [playingWord, setPlayingWord] = useState<TidWordEntry | null>(null);
  const [wordLetterIdx, setWordLetterIdx] = useState(0);
  const [playbackPaused, setPlaybackPaused] = useState(false);

  // Live camera word practice guide state
  const [selectedGuideWordId, setSelectedGuideWordId] = useState<string | null>(null);
  const [guideHandFilter, setGuideHandFilter] = useState<'all' | 'Tek el' | 'Çift el'>('all');

  // Camera state
  const [cameraStatus, setCameraStatus] = useState<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const [cameraError, setCameraError] = useState<string | null>(null);

  // Live UI readout
  const [display, setDisplay] = useState<LiveDisplayState>(INITIAL_DISPLAY);
  const [copied, setCopied] = useState(false);
  const [speaking, setSpeaking] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Smooth interpolated hands ref (prevents ALL jitter on both camera and dataset!)
  const smoothedHandsRef = useRef<DetectedHand[]>([]);
  const clipStartMsRef = useRef<number>(0);

  // Latest props/state in refs for rAF loop stability
  const modeRef = useRef(mode);
  const showLandmarksRef = useRef(showLandmarks);
  const swapHandsRef = useRef(swapHands);
  const activeLetterRef = useRef(activeLetter);
  const playingWordRef = useRef(playingWord);
  const wordLetterIdxRef = useRef(wordLetterIdx);
  const playbackPausedRef = useRef(playbackPaused);
  const modelRef = useRef(model);
  const datasetRef = useRef(dataset);
  const wordDatasetRef = useRef(wordDataset);
  const wordClipsRef = useRef(wordClips);
  const textRef = useRef(text);
  const onTextChangeRef = useRef(onTextChange);

  modeRef.current = mode;
  showLandmarksRef.current = showLandmarks;
  swapHandsRef.current = swapHands;
  activeLetterRef.current = activeLetter;
  playingWordRef.current = playingWord;
  wordLetterIdxRef.current = wordLetterIdx;
  playbackPausedRef.current = playbackPaused;
  modelRef.current = model;
  datasetRef.current = dataset;
  wordDatasetRef.current = wordDataset;
  wordClipsRef.current = wordClips;
  textRef.current = text;
  onTextChangeRef.current = onTextChange;

  const smootherRef = useRef<Smoother>(new Smoother(model?.classes ?? []));
  const wordTrackerRef = useRef<WordGestureTracker>(new WordGestureTracker());
  const wordHoldRef = useRef<{ word: string | null; since: number; lastAdded: string | null }>({
    word: null,
    since: 0,
    lastAdded: null,
  });

  useEffect(() => {
    if (!model) return;
    const prevText = smootherRef.current.text || textRef.current;
    const next = new Smoother(model.classes);
    if (prevText) next.appendText(prevText);
    smootherRef.current = next;
  }, [model]);

  useEffect(() => {
    if (smootherRef.current.text !== text) {
      smootherRef.current.clear();
      if (text) smootherRef.current.appendText(text);
    }
  }, [text]);

  useEffect(() => {
    if (cameraActive) {
      setSource('camera');
    } else if (source === 'camera') {
      setSource('dataset');
    }
  }, [cameraActive, source]);

  useEffect(() => {
    if (queuedWord) {
      onCameraToggle(false);
      setSource('dataset');
      setMode('word');
      setPlayingWord(queuedWord);
      setWordLetterIdx(0);
      setPlaybackPaused(false);
      setActiveLetter(queuedWord.spellLetters[0] ?? 'A');
      clipStartMsRef.current = performance.now();
      wordHoldRef.current = { word: null, since: performance.now() / 1000, lastAdded: null };
      smootherRef.current.handLost(performance.now() / 1000);
      onConsumeQueue();
    } else if (queuedLetter) {
      onCameraToggle(false);
      setSource('dataset');
      setMode('letter');
      setPlayingWord(null);
      setPlaybackPaused(false);
      setActiveLetter(queuedLetter);
      smootherRef.current.handLost(performance.now() / 1000);
      onConsumeQueue();
    }
  }, [queuedWord, queuedLetter, onConsumeQueue, onCameraToggle]);

  // Start / stop webcam when source === 'camera'
  useEffect(() => {
    smoothedHandsRef.current = [];
    wordTrackerRef.current.reset();
    if (source !== 'camera') {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      setCameraStatus('idle');
      setCameraError(null);
      return;
    }

    let cancelled = false;
    setCameraStatus('loading');
    setCameraError(null);

    (async () => {
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error('Tarayıcınız kamera erişimini desteklemiyor.');
        }
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        await getHandLandmarker();
        if (!cancelled) {
          setCameraStatus('ready');
        }
      } catch (err) {
        if (!cancelled) {
          const msg =
            err instanceof Error ? err.message : 'Kamera veya MediaPipe başlatılamadı.';
          setCameraError(
            msg.includes('Permission') || msg.includes('NotAllowed')
              ? 'Kamera izni reddedildi. Tarayıcı ayarlarından izin verebilir veya Hazır Veri Seti modunu kullanabilirsiniz.'
              : msg
          );
          setCameraStatus('error');
        }
      }
    })();

    return () => {
      cancelled = true;
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };
  }, [source]);

  // Main recognition & buttery-smooth canvas rendering loop
  useEffect(() => {
    let rafId = 0;
    let lastUiCommit = 0;
    let lastWordStepAt = performance.now();
    let landmarkerReady: Awaited<ReturnType<typeof getHandLandmarker>> | null = null;

    if (source === 'camera') {
      getHandLandmarker()
        .then((lm) => {
          landmarkerReady = lm;
        })
        .catch(() => {
          landmarkerReady = null;
        });
    }

    const tick = (nowMs: number) => {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      const curModel = modelRef.current;
      const curDataset = datasetRef.current;
      const nowSec = nowMs / 1000;

      if (ctx && curModel) {
        let nextDisplay: LiveDisplayState = INITIAL_DISPLAY;

        if (source === 'camera') {
          const video = videoRef.current;
          let rawHands: DetectedHand[] = [];
          if (video && video.readyState >= 2) {
            if (landmarkerReady) {
              rawHands = detectHandsOnVideo(landmarkerReady, video, nowMs, {
                swapHands: swapHandsRef.current,
              });
            }
            // Apply temporal EMA smoothing (alpha = 0.45) to eliminate live hand tremor
            const smoothHands =
              rawHands.length > 0
                ? lerpHands(smoothedHandsRef.current, rawHands, 0.45)
                : [];
            smoothedHandsRef.current = smoothHands;
            renderCameraFrame(ctx, video, smoothHands, showLandmarksRef.current);

            const features = extractFeatures(smoothHands);
            if (!features || smoothHands.length === 0) {
              smootherRef.current.handLost(nowSec);
              wordTrackerRef.current.reset();
              wordHoldRef.current = { word: null, since: nowSec, lastAdded: null };
            } else if (modeRef.current === 'word') {
              const wordPred = wordTrackerRef.current.classify(
                smoothHands,
                wordDatasetRef.current
              );
              const labels = smoothHands.map((h) => (h.label === 'Left' ? 'Sol' : 'Sağ'));
              if (wordPred) {
                const holdSec = 0.8;
                const wh = wordHoldRef.current;
                if (wh.word === wordPred.word) {
                  if (nowSec - wh.since >= holdSec && wh.lastAdded !== wordPred.word) {
                    const prefix =
                      smootherRef.current.text && !smootherRef.current.text.endsWith(' ')
                        ? ' '
                        : '';
                    smootherRef.current.appendText(`${prefix}${wordPred.word} `);
                    wh.lastAdded = wordPred.word;
                    onTextChangeRef.current(smootherRef.current.text);
                  }
                } else {
                  wordHoldRef.current = {
                    word: wordPred.word,
                    since: nowSec,
                    lastAdded: wh.lastAdded,
                  };
                }
                const holdProg =
                  wordHoldRef.current.lastAdded === wordPred.word
                    ? 0
                    : Math.min(1, (nowSec - wordHoldRef.current.since) / holdSec);

                nextDisplay = {
                  hasHand: true,
                  nHands: smoothHands.length,
                  handLabels: labels,
                  recognizedDisplay: wordPred.word,
                  conf: wordPred.confidence,
                  top3: [{ letter: wordPred.word, index: 0, prob: wordPred.confidence }],
                  hold: holdProg,
                  matchedWord: wordPred.entry,
                };
              } else {
                const probs = predictLetterProbs(curModel, features, smoothHands.length);
                const top3 = topKPredictions(probs, curModel.classes, 3);
                const stableLetter = smootherRef.current.update(top3[0].index, top3[0].prob, nowSec);
                if (smootherRef.current.text !== textRef.current) {
                  onTextChangeRef.current(smootherRef.current.text);
                }
                nextDisplay = {
                  hasHand: true,
                  nHands: smoothHands.length,
                  handLabels: labels,
                  recognizedDisplay: stableLetter,
                  conf: top3[0].prob,
                  top3,
                  hold: smootherRef.current.holdProgress(nowSec),
                  matchedWord: null,
                };
              }
            } else {
              const probs = predictLetterProbs(curModel, features, smoothHands.length);
              const top3 = topKPredictions(probs, curModel.classes, 3);
              const stableLetter = smootherRef.current.update(top3[0].index, top3[0].prob, nowSec);
              if (smootherRef.current.text !== textRef.current) {
                onTextChangeRef.current(smootherRef.current.text);
              }
              const labels = smoothHands.map((h) => (h.label === 'Left' ? 'Sol' : 'Sağ'));
              nextDisplay = {
                hasHand: true,
                nHands: smoothHands.length,
                handLabels: labels,
                recognizedDisplay: stableLetter,
                conf: top3[0].prob,
                top3,
                hold: smootherRef.current.holdProgress(nowSec),
                matchedWord: null,
              };
            }
          } else {
            renderDatasetFrame(ctx, [], false, {
              title: 'Kamera bekleniyor',
              subtitle: 'MediaPipe HandLandmarker hazırlanıyor',
            });
          }
        } else {
          // Dataset playback mode:
          // Case A: Real SignBridge (MIT) smoothed MediaPipe motion clip!
          const curWord = playingWordRef.current;
          const motionClip = curWord ? wordClipsRef.current[curWord.word] : undefined;

          if (curWord && motionClip && motionClip.frames.length > 0 && !playbackPausedRef.current) {
            const elapsedSec = Math.max(0, (nowMs - clipStartMsRef.current) / 1000);
            const totalFrames = motionClip.frames.length;
            // Smooth ping-pong motion at gentle 18 FPS so hand glides cleanly back and forth
            const cycleLen = Math.max(1, (totalFrames - 1) * 2);
            const rawPos = (elapsedSec * 18) % cycleLen;
            const framePos = rawPos <= totalFrames - 1 ? rawPos : cycleLen - rawPos;
            const frame126 = interpolateMotionFrame(motionClip.frames, framePos);

            renderMotionClipFrame(ctx, frame126, showLandmarksRef.current, {
              title: `TİD hareket kaydı: ${curWord.word}`,
              subtitle: `${motionClip.source} · gerçek MediaPipe sekansı (${totalFrames} kare)`,
            });

            // Hold for 1.0s then append whole word cleanly
            const wh = wordHoldRef.current;
            if (wh.word !== curWord.word) {
              wordHoldRef.current = { word: curWord.word, since: nowSec, lastAdded: wh.lastAdded };
            } else if (nowSec - wh.since >= 1.0 && wh.lastAdded !== curWord.word) {
              const prefix =
                smootherRef.current.text && !smootherRef.current.text.endsWith(' ') ? ' ' : '';
              smootherRef.current.appendText(`${prefix}${curWord.word} `);
              wh.lastAdded = curWord.word;
              onTextChangeRef.current(smootherRef.current.text);
            }

            const holdProg =
              wordHoldRef.current.lastAdded === curWord.word
                ? 0
                : Math.min(1, (nowSec - wordHoldRef.current.since) / 1.0);

            nextDisplay = {
              hasHand: true,
              nHands: 1,
              handLabels: ['TİD'],
              recognizedDisplay: curWord.word,
              conf: 0.96,
              top3: [{ letter: curWord.word, index: 0, prob: 0.96 }],
              hold: holdProg,
              matchedWord: curWord,
            };
          } else {
            // Case B: Smooth, ZERO-JITTER canonical pose playback from landmarks.csv (single letter or AUTSL word spelling)
            let targetLetter = activeLetterRef.current;

            if (curWord && !playbackPausedRef.current) {
              const stepElapsed = nowMs - lastWordStepAt;
              if (stepElapsed > 1400) {
                lastWordStepAt = nowMs;
                const nextIdx = wordLetterIdxRef.current + 1;
                if (nextIdx < curWord.spellLetters.length) {
                  wordLetterIdxRef.current = nextIdx;
                  setWordLetterIdx(nextIdx);
                  smootherRef.current.handLost(nowSec);
                } else {
                  if (smootherRef.current.text && !smootherRef.current.text.endsWith(' ')) {
                    smootherRef.current.addSpace();
                    onTextChangeRef.current(smootherRef.current.text);
                  }
                  playingWordRef.current = null;
                  setPlayingWord(null);
                }
              }
              targetLetter = curWord.spellLetters[wordLetterIdxRef.current] ?? targetLetter;
              if (targetLetter !== activeLetterRef.current) {
                activeLetterRef.current = targetLetter;
                setActiveLetter(targetLetter);
              }
            }

            const letterFrames = curDataset?.samples[targetLetter];
            const steadyFrame = letterFrames?.[0];

            if (steadyFrame && !playbackPausedRef.current) {
              const features = Float32Array.from(steadyFrame);
              const targetHands = parseFeaturesToHands(features);
              // Smoothly glide from previous pose to target pose with ZERO jitter!
              const smoothHands = lerpHands(smoothedHandsRef.current, targetHands, 0.22);
              smoothedHandsRef.current = smoothHands;

              const overlayCaption = curWord
                ? {
                    title: `AUTSL kelime canlandırma: ${curWord.word} (${curWord.english})`,
                    subtitle: `Harf ${wordLetterIdxRef.current + 1}/${curWord.spellLetters.length}: ${targetLetter} · sabit iskelet geçişi`,
                  }
                : {
                    title: `Hazır alfabe örneği: ${targetLetter}`,
                    subtitle: `landmarks.csv · sabit referans el pozu`,
                  };

              renderDatasetFrame(ctx, smoothHands, showLandmarksRef.current, overlayCaption);

              const probs = forwardSoftmax(curModel, features);
              const top3 = topKPredictions(probs, curModel.classes, 3);
              const stableLetter = smootherRef.current.update(top3[0].index, top3[0].prob, nowSec);
              if (smootherRef.current.text !== textRef.current) {
                onTextChangeRef.current(smootherRef.current.text);
              }

              const labels = targetHands.map((h) => (h.label === 'Left' ? 'Sol' : 'Sağ'));
              nextDisplay = {
                hasHand: true,
                nHands: targetHands.length,
                handLabels: labels,
                recognizedDisplay: stableLetter,
                conf: top3[0].prob,
                top3,
                hold: smootherRef.current.holdProgress(nowSec),
                matchedWord: curWord ?? null,
              };
            } else {
              renderDatasetFrame(ctx, [], false, {
                title: 'Veri seti oynatma duraklatıldı',
                subtitle: 'Devam etmek için bir harf veya kelime seçin',
              });
              smootherRef.current.handLost(nowSec);
            }
          }
        }

        if (nowMs - lastUiCommit >= 65) {
          lastUiCommit = nowMs;
          setDisplay(nextDisplay);
        }
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [source]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
      if (e.code === 'Space') {
        e.preventDefault();
        smootherRef.current.addSpace();
        onTextChangeRef.current(smootherRef.current.text);
      } else if (e.code === 'Backspace') {
        e.preventDefault();
        smootherRef.current.backspace();
        onTextChangeRef.current(smootherRef.current.text);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const suggestions = useMemo(
    () => matchWordSuggestions(text, wordDataset, 6),
    [text, wordDataset]
  );
  const recognizedWords = useMemo(
    () => extractRecognizedWords(text, wordDataset),
    [text, wordDataset]
  );
  const liveGuideWords = useMemo(
    () => wordDataset.filter((w) => Boolean(w.liveGestureId)),
    [wordDataset]
  );
  const filteredLiveGuideWords = useMemo(() => {
    if (guideHandFilter === 'all') return liveGuideWords;
    return liveGuideWords.filter((w) => w.hands === guideHandFilter);
  }, [liveGuideWords, guideHandFilter]);

  const selectedGuideEntry = useMemo(() => {
    if (selectedGuideWordId) {
      const found = liveGuideWords.find((w) => w.id === selectedGuideWordId);
      if (found) return found;
    }
    return liveGuideWords.find((w) => w.word === 'MERHABA') ?? liveGuideWords[0] ?? null;
  }, [liveGuideWords, selectedGuideWordId]);

  const activeHowToEntry: TidWordEntry | null = useMemo(() => {
    if (source === 'dataset') {
      return playingWord;
    }
    if (mode === 'word') {
      return display.matchedWord ?? selectedGuideEntry;
    }
    return null;
  }, [source, mode, playingWord, display.matchedWord, selectedGuideEntry]);

  const handleModeChange = (nextMode: RecognitionMode) => {
    setMode(nextMode);
    if (nextMode === 'word' && source === 'dataset' && !playingWord) {
      const starter = wordDataset.find((w) => w.word === 'MERHABA') ?? wordDataset[0];
      if (starter) {
        setPlayingWord(starter);
        setWordLetterIdx(0);
        setPlaybackPaused(false);
        setActiveLetter(starter.spellLetters[0] ?? 'M');
        clipStartMsRef.current = performance.now();
        wordHoldRef.current = { word: null, since: performance.now() / 1000, lastAdded: null };
        smootherRef.current.handLost(performance.now() / 1000);
      }
    }
  };

  const handleSelectLetter = (letter: string) => {
    setMode('letter');
    setPlayingWord(null);
    setPlaybackPaused(false);
    setActiveLetter(letter);
    smootherRef.current.handLost(performance.now() / 1000);
  };

  const handlePlayWord = (wordStr: string) => {
    const entry = wordDataset.find((w) => w.word === wordStr);
    if (!entry) return;
    if (source === 'camera') {
      onCameraToggle(false);
      setSource('dataset');
    }
    setMode('word');
    setPlayingWord(entry);
    setWordLetterIdx(0);
    setPlaybackPaused(false);
    setActiveLetter(entry.spellLetters[0] ?? 'A');
    clipStartMsRef.current = performance.now();
    wordHoldRef.current = { word: null, since: performance.now() / 1000, lastAdded: null };
    smootherRef.current.handLost(performance.now() / 1000);
  };

  const handleAddSpace = () => {
    smootherRef.current.addSpace();
    onTextChange(smootherRef.current.text);
  };

  const handleBackspace = () => {
    smootherRef.current.backspace();
    onTextChange(smootherRef.current.text);
  };

  const handleClear = () => {
    smootherRef.current.clear();
    onTextChange('');
  };

  const handleCompleteWord = (word: string) => {
    smootherRef.current.replaceLastWord(word);
    onTextChange(smootherRef.current.text);
  };

  const handleCopy = async () => {
    if (!text.trim()) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard API may be unavailable
    }
  };

  const handleSpeak = () => {
    if (!text.trim() || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text.trim());
    utter.lang = 'tr-TR';
    utter.rate = 0.95;
    utter.onstart = () => setSpeaking(true);
    utter.onend = () => setSpeaking(false);
    utter.onerror = () => setSpeaking(false);
    window.speechSynthesis.speak(utter);
  };

  const isLongWord = (display.recognizedDisplay?.length ?? 0) > 2;
  const confPct = Math.round(display.conf * 100);
  const holdPct = Math.round(display.hold * 100);
  const confHigh = display.conf >= CONF_THRESHOLD;

  const statusText = !display.hasHand
    ? 'El bekleniyor...'
    : display.recognizedDisplay === null
      ? `${display.nHands} el algılandı · emin değilim`
      : display.handLabels[0] === 'TİD'
        ? 'Açık kaynak TİD gerçek hareket kaydı'
        : `${display.nHands} el algılandı (${display.handLabels.join(', ')})`;

  const altText =
    display.top3.length > 1
      ? display.top3
          .slice(1)
          .map((item) => `${item.letter} %${Math.round(item.prob * 100)}`)
          .join('  ·  ')
      : '';

  return (
    <div className="space-y-6">
      {/* Workspace Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#232a3b] pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#e8ebf2]">
            Gerçek Zamanlı İşaret Dili Tanıma
          </h1>
          <p className="mt-1 text-sm text-[#8a93a8]">
            Kendi TİD alfabe modeliniz + açık kaynak AUTSL (226 kelime) ve gerçek TİD hareket kayıtları (11 kelime) ile canlı tanıma.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div
            role="group"
            aria-label="Giriş kaynağı"
            className="inline-flex items-center rounded-lg border border-[#232a3b] bg-[#141923] p-1"
          >
            <button
              type="button"
              onClick={() => {
                onCameraToggle(false);
                setSource('dataset');
              }}
              className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                source === 'dataset'
                  ? 'bg-[#252c3f] text-[#e8ebf2]'
                  : 'text-[#8a93a8] hover:text-[#e8ebf2]'
              }`}
            >
              Hazır Veri Seti
            </button>
            <button
              type="button"
              onClick={() => {
                onCameraToggle(true);
                setSource('camera');
              }}
              className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                source === 'camera'
                  ? 'bg-[#252c3f] text-[#e8ebf2]'
                  : 'text-[#8a93a8] hover:text-[#e8ebf2]'
              }`}
            >
              Canlı Kamera
            </button>
          </div>

          <div
            role="group"
            aria-label="Tanıma modu"
            className="inline-flex items-center rounded-lg border border-[#232a3b] bg-[#141923] p-1"
          >
            <button
              type="button"
              onClick={() => handleModeChange('letter')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                mode === 'letter'
                  ? 'bg-sky-500/20 text-sky-300'
                  : 'text-[#8a93a8] hover:text-[#e8ebf2]'
              }`}
            >
              Harf Modu (MLP)
            </button>
            <button
              type="button"
              onClick={() => handleModeChange('word')}
              className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                mode === 'word'
                  ? 'bg-sky-500/20 text-sky-300'
                  : 'text-[#8a93a8] hover:text-[#e8ebf2]'
              }`}
            >
              Kelime Modu
            </button>
          </div>
        </div>
      </div>

      {/* Main Split Stage */}
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
        <section className="space-y-4 lg:col-span-7">
          <div className="relative overflow-hidden rounded-xl border border-[#232a3b] bg-[#0b0e14]">
            <video ref={videoRef} playsInline muted className="hidden" />
            <canvas
              ref={canvasRef}
              width={640}
              height={480}
              data-testid="recognition-canvas"
              className="mx-auto block aspect-[4/3] max-h-[410px] w-full bg-[#0b0e14] object-contain"
            />

            {source === 'camera' && cameraStatus === 'loading' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#0b0e14]/85 px-6 text-center">
                <Camera className="mb-3 h-7 w-7 text-sky-400" aria-hidden="true" />
                <p className="text-sm font-medium text-[#e8ebf2]">
                  Kamera ve MediaPipe el algılama hazırlanıyor...
                </p>
              </div>
            )}

            {source === 'camera' && cameraStatus === 'error' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#0b0e14]/92 px-6 text-center">
                <VideoOff className="mb-3 h-7 w-7 text-amber-400" aria-hidden="true" />
                <p className="max-w-md text-sm font-medium text-[#e8ebf2]">
                  Kamera başlatılamadı
                </p>
                <p className="mt-1.5 max-w-md text-xs text-[#8a93a8]">{cameraError}</p>
                <button
                  type="button"
                  onClick={() => {
                    onCameraToggle(false);
                    setSource('dataset');
                  }}
                  className="mt-4 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 transition-colors hover:bg-sky-400"
                >
                  Hazır Veri Seti ile Devam Et
                </button>
              </div>
            )}
          </div>

          {source === 'dataset' ? (
            <div className="space-y-4 rounded-xl border border-[#232a3b] bg-[#141923] p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-medium text-[#8a93a8]">
                  Açık kaynak TİD hareket kayıtları ({Object.keys(wordClips).length} gerçek hareket)
                </div>
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={() => setPlaybackPaused((p) => !p)}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-[#cbd5e1] transition-colors hover:text-white"
                  >
                    {playbackPaused ? (
                      <>
                        <Play className="h-3.5 w-3.5" aria-hidden="true" />
                        Devam Et
                      </>
                    ) : (
                      <>
                        <Square className="h-3.5 w-3.5" aria-hidden="true" />
                        Duraklat
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={onOpenWordDataset}
                    className="text-xs font-medium text-sky-400 transition-colors hover:text-sky-300"
                  >
                    Tüm Kelimeler ({wordDataset.length})
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {QUICK_WORDS.map((word) => {
                  const active = playingWord?.word === word;
                  const hasClip = Boolean(wordClips[word]);
                  return (
                    <button
                      key={word}
                      type="button"
                      onClick={() => handlePlayWord(word)}
                      className={`rounded-md border px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                        active
                          ? 'border-emerald-500/60 bg-emerald-500/15 text-emerald-300'
                          : hasClip
                            ? 'border-sky-500/35 bg-[#182133] text-[#e8ebf2] hover:border-sky-400'
                            : 'border-[#252c3f] bg-[#181d2a] text-[#cbd5e1] hover:border-sky-500/50 hover:text-white'
                      }`}
                    >
                      {word}
                    </button>
                  );
                })}
              </div>

              <div className="border-t border-[#232a3b] pt-3">
                <div className="mb-2 flex items-center justify-between text-xs text-[#8a93a8]">
                  <span>Alfabe veri setiniz (28 harf · 1.296 örnek)</span>
                  <span className="font-mono tabular-nums">Seçili: {activeLetter}</span>
                </div>
                <div className="grid grid-cols-7 gap-1.5 sm:grid-cols-14">
                  {(dataset?.classes ?? model?.classes ?? []).map((letter) => {
                    const isSelected = !playingWord && activeLetter === letter && !playbackPaused;
                    return (
                      <button
                        key={letter}
                        type="button"
                        onClick={() => handleSelectLetter(letter)}
                        aria-label={`Harf örneği ${letter}`}
                        className={`flex h-9 items-center justify-center rounded-md border font-mono text-sm font-medium transition-colors ${
                          isSelected
                            ? 'border-sky-400 bg-sky-500/20 text-sky-200'
                            : 'border-[#232a3b] bg-[#181d2a] text-[#cbd5e1] hover:border-[#3b4661] hover:text-white'
                        }`}
                      >
                        {letter}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          ) : (
            <div
              data-testid="live-camera-words-guide"
              className="space-y-3 rounded-xl border border-[#232a3b] bg-[#141923] p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-medium text-[#e8ebf2]">
                  {mode === 'word'
                    ? `Kamerada Algılanan Kelimeler Rehberi (${liveGuideWords.length} kelime)`
                    : 'Canlı Harf Tanıma (Ayna hizalamalı)'}
                </div>
                <label className="inline-flex items-center gap-2 text-xs text-[#cbd5e1] select-none">
                  <input
                    type="checkbox"
                    checked={swapHands}
                    onChange={(e) => setSwapHands(e.target.checked)}
                    className="h-3.5 w-3.5 rounded border-[#334155] bg-[#181d2a] accent-sky-500"
                  />
                  <span>El yönünü çevir (Sol ↔ Sağ)</span>
                </label>
              </div>

              {mode === 'word' ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#8a93a8]">
                    <span>
                      Nasıl yapıldığını görmek ve denemek için bir kelime seçin:
                    </span>
                    <div
                      role="group"
                      aria-label="El sayısı filtresi"
                      className="inline-flex items-center gap-1 rounded-md border border-[#232a3b] bg-[#0f1219] p-0.5"
                    >
                      {(['all', 'Tek el', 'Çift el'] as const).map((opt) => (
                        <button
                          key={opt}
                          type="button"
                          onClick={() => setGuideHandFilter(opt)}
                          className={`rounded px-2 py-0.5 text-[11px] font-medium whitespace-nowrap transition-colors ${
                            guideHandFilter === opt
                              ? 'bg-[#252c3f] text-[#e8ebf2]'
                              : 'text-[#8a93a8] hover:text-[#e8ebf2]'
                          }`}
                        >
                          {opt === 'all' ? 'Tümü' : opt}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-1.5">
                    {filteredLiveGuideWords.map((entry) => {
                      const isDetected = display.matchedWord?.id === entry.id;
                      const isSelected = !isDetected && selectedGuideEntry?.id === entry.id;
                      return (
                        <button
                          key={entry.id}
                          type="button"
                          onClick={() => setSelectedGuideWordId(entry.id)}
                          className={`rounded-md border px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
                            isDetected
                              ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                              : isSelected
                                ? 'border-sky-400 bg-sky-500/20 text-sky-200'
                                : 'border-[#252c3f] bg-[#181d2a] text-[#cbd5e1] hover:border-sky-500/50 hover:text-white'
                          }`}
                        >
                          {entry.word}
                        </button>
                      );
                    })}
                  </div>

                  <p className="border-t border-[#232a3b] pt-2.5 text-xs leading-relaxed text-[#8a93a8]">
                    Bu {liveGuideWords.length} kelime kamerada doğrudan el şekli, konumu ve hareketiyle algılanır. Listedeki diğer 226 AUTSL kelimesini harf harf gösterdiğinizde sağdaki önerilerden tek tıkla tamamlayabilirsiniz.
                  </p>
                </>
              ) : (
                <div className="space-y-2 text-xs leading-relaxed text-[#8a93a8]">
                  <p>
                    Sol eliniz mavi (<span className="text-sky-300">Sol El</span>), sağ eliniz yeşil (<span className="text-emerald-300">Sağ El</span>) iskeletle birebir hizalanır. Harfi ~1 saniye sabit tuttuğunuzda metne eklenir.
                  </p>
                  <div className="grid grid-cols-1 gap-2 border-t border-[#232a3b] pt-2 sm:grid-cols-2">
                    <div>
                      <span className="font-medium text-[#cbd5e1]">Tek elli TİD harfleri (8):</span>{' '}
                      <span className="font-mono text-[#94a3b8]">C I J L O P U V</span>
                    </div>
                    <div>
                      <span className="font-medium text-[#cbd5e1]">Çift elli TİD harfleri (20):</span>{' '}
                      <span className="font-mono text-[#94a3b8]">A B Ç D E F G H İ K M N Ö R S Ş T Ü Y Z</span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Right Recognition HUD */}
        <aside className="rounded-xl border border-[#232a3b] bg-[#141923] p-5 lg:col-span-5">
          <div className="flex items-start justify-between gap-4">
            <div className="text-xs font-medium text-[#8a93a8]">
              {mode === 'word' || isLongWord ? 'Tanınan Kelime' : 'Tanınan Harf'}
            </div>
            <div className="font-mono text-xs text-[#8a93a8] tabular-nums">
              {display.hasHand ? `Güven: %${confPct}` : 'Güven: –'}
            </div>
          </div>

          <div
            data-testid="recognized-symbol"
            className={`mt-2 flex min-h-[96px] items-center justify-center rounded-lg border border-[#232a3b] bg-[#0f1219] px-4 text-center font-bold tracking-tight ${
              isLongWord ? 'text-3xl' : 'text-7xl'
            } ${
              !display.hasHand
                ? 'text-[#64748b]'
                : display.recognizedDisplay === null
                  ? 'text-amber-400'
                  : 'text-emerald-400'
            }`}
          >
            {!display.hasHand ? '–' : display.recognizedDisplay ?? '?'}
          </div>

          <div className="mt-4 space-y-1.5">
            <div className="h-2 w-full overflow-hidden rounded-full bg-[#252c3f]">
              <div
                className={`h-full transition-all duration-100 ${
                  !display.hasHand
                    ? 'bg-[#475569]'
                    : confHigh
                      ? 'bg-emerald-400'
                      : 'bg-rose-400'
                }`}
                style={{ width: `${display.hasHand ? confPct : 0}%` }}
              />
            </div>

            <div className="flex items-center justify-between text-xs">
              <span
                className={
                  display.hasHand && display.recognizedDisplay === null
                    ? 'text-amber-400'
                    : 'text-[#8a93a8]'
                }
              >
                {statusText}
              </span>
              {altText && (
                <span className="font-mono text-[11px] text-[#8a93a8] tabular-nums">
                  Diğer: {altText}
                </span>
              )}
            </div>
          </div>

          <div className="mt-4 space-y-1.5">
            <div className="flex items-center justify-between text-xs text-[#8a93a8]">
              <span>
                {source === 'camera' && mode === 'word'
                  ? 'Metne ekleniyor (~0.8 sn sabit tut)'
                  : 'Metne ekleniyor (~1 sn sabit tut)'}
              </span>
              <span className="font-mono tabular-nums">%{holdPct}</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#252c3f]">
              <div
                className="h-full bg-emerald-400 transition-all duration-75"
                style={{ width: `${holdPct}%` }}
              />
            </div>
          </div>

          {/* Always-visible How-To-Sign Guide right next to the skeleton */}
          <div
            data-testid="how-to-sign-card"
            className="mt-4 rounded-lg border border-[#232a3b] bg-[#0f1219] p-3.5"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-300">
                <Hand className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Nasıl Yapılır?</span>
              </div>
              {activeHowToEntry ? (
                <span
                  className={`text-[11px] font-medium ${
                    source === 'camera' && display.matchedWord?.id === activeHowToEntry.id
                      ? 'text-emerald-400'
                      : 'text-[#8a93a8]'
                  }`}
                >
                  {source === 'camera' && display.matchedWord?.id === activeHowToEntry.id
                    ? 'Kamerada algılandı'
                    : activeHowToEntry.hands}
                </span>
              ) : (
                <button
                  type="button"
                  onClick={() => handleModeChange('word')}
                  className="text-[11px] font-medium text-sky-400 transition-colors hover:text-sky-300"
                >
                  Kelime rehberine geç
                </button>
              )}
            </div>

            {activeHowToEntry ? (
              <div className="mt-2 space-y-1.5">
                <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                  <span className="text-sm font-semibold text-[#e8ebf2]">
                    {activeHowToEntry.word}
                  </span>
                  <span className="text-xs text-[#8a93a8]">
                    {activeHowToEntry.english}
                    {' · '}
                    {activeHowToEntry.hasMotionClip
                      ? 'Gerçek TİD hareket kaydı'
                      : activeHowToEntry.liveGestureId
                        ? 'Canlı kamera algılama'
                        : 'AUTSL sözlük'}
                  </span>
                </div>
                <p className="text-xs leading-relaxed text-[#cbd5e1]">
                  {activeHowToEntry.signDescription}
                </p>
                {source === 'dataset' &&
                  playingWord &&
                  !wordClips[playingWord.word] &&
                  playingWord.spellLetters.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1 pt-1 font-mono text-[11px] text-[#8a93a8]">
                      <span>İskelet harf akışı:</span>
                      {playingWord.spellLetters.map((ltr, i) => (
                        <span
                          key={`${ltr}-${i}`}
                          className={
                            i === wordLetterIdx
                              ? 'font-semibold text-sky-300'
                              : 'text-[#64748b]'
                          }
                        >
                          {ltr}
                        </span>
                      ))}
                    </div>
                  )}
              </div>
            ) : (
              <div className="mt-2 space-y-1">
                <div className="text-sm font-semibold text-[#e8ebf2]">
                  {source === 'dataset'
                    ? `${activeLetter} Harfi Referans Pozu`
                    : display.recognizedDisplay
                      ? `${display.recognizedDisplay} Harfi`
                      : 'Harf Modu (28 Sınıf MLP)'}
                </div>
                <p className="text-xs leading-relaxed text-[#cbd5e1]">
                  {source === 'dataset'
                    ? `Soldaki iskelet, kendi landmarks.csv veri setinizdeki "${activeLetter}" harfinin ${
                        display.nHands === 2 ? 'çift elli' : 'tek elli'
                      } sabit referans duruşunu gösterir. Kelimelerin nasıl yapıldığını görmek için bir kelime seçin.`
                    : 'Elinizi kamerada harf pozunda ~1 saniye sabit tutun. Metne harf eklendikçe altta 226 kelimelik AUTSL önerileri otomatik açılır.'}
                </p>
              </div>
            )}
          </div>

          <div className="mt-5 border-t border-[#232a3b] pt-4">
            <div className="mb-2 flex items-center justify-between">
              <label htmlFor="recognized-text-box" className="text-xs font-medium text-[#8a93a8]">
                Oluşturulan Metin
              </label>
              <span className="font-mono text-xs text-[#8a93a8] tabular-nums">
                {text.length} karakter
              </span>
            </div>

            <div
              id="recognized-text-box"
              data-testid="accumulated-text"
              className={`min-h-[88px] rounded-lg border border-[#232a3b] bg-[#181d2a] px-3.5 py-3 text-lg leading-relaxed break-words ${
                text ? 'text-[#e8ebf2]' : 'text-[#64748b]'
              }`}
            >
              {text || 'Harfi gösterin veya hazır veri setinden seçin...'}
            </div>

            {suggestions.length > 0 && (
              <div className="mt-3">
                <div className="mb-1.5 flex items-center gap-1.5 text-xs text-[#8a93a8]">
                  <Sparkles className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
                  <span>AUTSL veri setinden kelime önerileri</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {suggestions.map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      onClick={() => handleCompleteWord(entry.word)}
                      className="rounded-md border border-sky-500/40 bg-sky-500/10 px-2.5 py-1 text-xs font-medium text-sky-200 transition-colors hover:bg-sky-500/20"
                    >
                      {entry.word}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {recognizedWords.length > 0 && (
              <div className="mt-2.5 text-xs text-emerald-400/90">
                Algılanan TİD kelimeleri:{' '}
                <span className="font-medium text-emerald-300">
                  {recognizedWords.map((w) => w.word).join(' · ')}
                </span>
              </div>
            )}

            <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-5">
              <button
                type="button"
                onClick={handleAddSpace}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#2a3347] bg-[#1e2536] px-2.5 py-2 text-xs font-medium text-[#e8ebf2] whitespace-nowrap transition-colors hover:border-sky-500/50 hover:bg-[#252e42]"
              >
                <Space className="h-3.5 w-3.5" aria-hidden="true" />
                Boşluk
              </button>
              <button
                type="button"
                onClick={handleBackspace}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#2a3347] bg-[#1e2536] px-2.5 py-2 text-xs font-medium text-[#e8ebf2] whitespace-nowrap transition-colors hover:border-sky-500/50 hover:bg-[#252e42]"
              >
                <Delete className="h-3.5 w-3.5" aria-hidden="true" />
                Sil
              </button>
              <button
                type="button"
                onClick={handleClear}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#2a3347] bg-[#1e2536] px-2.5 py-2 text-xs font-medium text-[#e8ebf2] whitespace-nowrap transition-colors hover:border-rose-500/50 hover:bg-[#252e42]"
              >
                <Eraser className="h-3.5 w-3.5" aria-hidden="true" />
                Temizle
              </button>
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#2a3347] bg-[#1e2536] px-2.5 py-2 text-xs font-medium text-[#e8ebf2] whitespace-nowrap transition-colors hover:border-sky-500/50 hover:bg-[#252e42]"
              >
                {copied ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                    Kopyalandı
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                    Kopyala
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={handleSpeak}
                disabled={!text.trim()}
                className="col-span-2 inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#2a3347] bg-[#1e2536] px-2.5 py-2 text-xs font-medium text-[#e8ebf2] whitespace-nowrap transition-colors hover:border-emerald-500/50 hover:bg-[#252e42] disabled:opacity-45 sm:col-span-1"
              >
                <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
                {speaking ? 'Okuyor' : 'Seslendir'}
              </button>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#232a3b] pt-3.5 text-xs text-[#8a93a8]">
            <label className="inline-flex items-center gap-2 select-none">
              <input
                type="checkbox"
                checked={showLandmarks}
                onChange={(e) => setShowLandmarks(e.target.checked)}
                className="h-4 w-4 rounded border-[#334155] bg-[#181d2a] accent-sky-500"
              />
              <span>El iskeletini göster</span>
            </label>

            <label className="inline-flex items-center gap-2 select-none">
              <input
                type="checkbox"
                checked={showDebug}
                onChange={(e) => setShowDebug(e.target.checked)}
                className="h-4 w-4 rounded border-[#334155] bg-[#181d2a] accent-sky-500"
              />
              <span>Tanı bilgisi</span>
            </label>
          </div>

          {showDebug && (
            <div className="mt-3 rounded-lg border border-[#232a3b] bg-[#0f1219] p-3 font-mono text-[11px] text-[#94a3b8] tabular-nums">
              <div>
                Model: SignMLP ({model?.inDim ?? 126} → 128 → 64 → {model?.classes.length ?? 28})
              </div>
              <div>
                Kelime veri seti: AUTSL (226) + TİD hareket kayıtları ({Object.keys(wordClips).length})
              </div>
              <div>
                Algılanan el: {display.nHands} ({display.handLabels.join(', ') || 'yok'})
              </div>
              <div>
                Canlı algılanan kelime sınıfı: {liveGuideWords.length} hareket + 28 harf MLP
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
};
