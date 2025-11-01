using System;
using OpenCvSharp; // OpenCvSharp kütüphanesini ekliyoruz

namespace OpenCvNesneTanima
{
    class Program
    {
        static void Main(string[] args)
        {
            // 1. Gerekli dosyaların yollarını belirle
            // Bu dosyanın "Copy to Output Directory" ayarının "Copy if newer" olduğundan emin olun.
            string cascadePath = "haarcascade_frontalface_default.xml";

            // 2. Cascade Sınıflandırıcısını yükle
            CascadeClassifier cascade;
            try
            {
                cascade = new CascadeClassifier(cascadePath);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Hata: Cascade dosyası yüklenemedi. Dosya yolu doğru mu?");
                Console.WriteLine(ex.Message);
                Console.ReadKey();
                return;
            }

            // 3. Web Kamerasını Başlat (0, varsayılan kameradır)
            VideoCapture capture = new VideoCapture(0);
            if (!capture.IsOpened())
            {
                Console.WriteLine("Hata: Web kamerası açılamadı.");
                Console.ReadKey();
                return;
            }

            // Görüntüyü göstereceğimiz pencereyi oluştur
            string windowName = "Canli Yuz Tanima (Cikis icin 'q' basin)";
            Cv2.NamedWindow(windowName, WindowFlags.AutoSize);            
            Mat frame = new Mat();
            Mat gray = new Mat();

            Console.WriteLine("Kamera başlatıldı. Çıkış yapmak için 'q' tuşuna basın.");

            // 4. Ana Döngü: Kameradan görüntü al ve işle
            while (true)
            {
                // Kameradan bir kare (frame) oku
                capture.Read(frame);

                // Görüntü boşsa döngüden çık
                if (frame.Empty())
                    break;

                // 5. Görüntüyü Gri Tonlamaya Çevir
                // Haar cascade, gri tonlamalı görüntülerde daha hızlı çalışır
                Cv2.CvtColor(frame, gray, ColorConversionCodes.BGR2GRAY);

                // Görüntü kalitesini iyileştirmek için histogram eşitleme (Opsiyonel ama faydalı)
                Cv2.EqualizeHist(gray, gray);

                // 6. Nesne (Yüz) Tespiti
                // DetectMultiScale, görüntüdeki farklı boyutlardaki yüzleri arar
                // scaleFactor: Görüntü piramidinde ne kadar küçültüleceği.
                // minNeighbors: Bir yüzü onaylamak için gereken komşu sayısı.
                Rect[] faces = cascade.DetectMultiScale(
                    image: gray,
                    scaleFactor: 1.1,
                    minNeighbors: 5,
                    flags: HaarDetectionTypes.DoRoughSearch | HaarDetectionTypes.ScaleImage,
                    minSize: new Size(30, 30)
                );

                // 7. Tespit Edilen Yüzleri Çizdir
                foreach (Rect face in faces)
                {
                    // Tespit edilen yüzün etrafına yeşil bir dikdörtgen çiz
                    Cv2.Rectangle(
                        img: frame,
                        rect: face,
                        color: Scalar.LimeGreen, // Yeşil renk
                        thickness: 2
                    );
                }

                // 8. Sonucu Göster
                Cv2.ImShow(windowName, frame);

                // 'q' tuşuna basılırsa döngüden çık
                char key = (char)Cv2.WaitKey(10); // 10 milisaniye bekle
                if (key == 'q' || key == 'Q')
                {
                    break;
                }
            }

            // 9. Kaynakları Serbest Bırak
            capture.Release();
            Cv2.DestroyAllWindows();
            frame.Dispose();
            gray.Dispose();
            cascade.Dispose();

            Console.WriteLine("Uygulama kapatıldı.");
        }
    }
}