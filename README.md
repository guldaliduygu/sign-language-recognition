# Türk İşaret Dili (TİD) Tanıma Sistemi

MediaPipe el iskeleti ve önceden eğitilmiş MLP sinir ağı ile gerçek zamanlı Türk İşaret Dili (TİD) harf ve kelime tanıma web uygulaması.

## Özellikler

- **Canlı Harf Tanıma (SignMLP)**: `models/sign_mlp.pt` ağırlıkları doğrudan tarayıcıda çalışarak 28 TİD harfini gerçek zamanlı tanır, 10 karelik oylama ve 1 saniyelik sabit tutma mekanizmasıyla metin oluşturur.
- **Hazır TİD Kelime Veri Seti**: 32 günlük TİD kelimesi, kategori/arama filtreleri, canlı el iskeleti canlandırma, akıllı kelime tamamlama önerileri ve doğrudan kamera hareketi algılama.
- **Model ve Eğitim**: Kayıtlı eğitim eğrileri (`curves.png`) ve karmaşıklık matrisi (`confusion_matrix.png`) inceleme, tarayıcıda kronolojik %70/15/15 bölmeyle yeniden MLP eğitme ve CSV dışa aktarma.
- **Türkçe Seslendirme**: Oluşturulan kelimeleri ve cümleleri tek tıkla sesli okuma.

## Çalıştırma

```bash
npm install
npm run dev
```
