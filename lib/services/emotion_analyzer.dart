import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import '../models/emotion_result.dart';

class EmotionAnalyzer {
  EmotionAnalyzer()
    : faceDetector = FaceDetector(
        options: FaceDetectorOptions(
          enableClassification: true,
          enableLandmarks: false,
          enableContours: true,
          enableTracking: true,
          minFaceSize: 0.1,
          performanceMode: FaceDetectorMode.fast,
        ),
      );

  final FaceDetector faceDetector;

  EmotionResult analyze(Face face) {
    final smile = face.smilingProbability ?? 0.0;
    final leftEyeOpen = face.leftEyeOpenProbability ?? 0.5;
    final rightEyeOpen = face.rightEyeOpenProbability ?? 0.5;

    final frownScore = _detectFrown(face);
    final stressScore =
      _detectEyebrowRaise(face) * 0.7 + ((leftEyeOpen + rightEyeOpen) / 2.0) * 0.3;
    final tirednessScore = _detectTiredness(leftEyeOpen, rightEyeOpen);

    var emotion = 'Neutral';
    var confidence = 0.5;

    if (smile > 0.85) {
      emotion = 'Happy';
      confidence = smile;
    } else if (frownScore > 0.52 && smile < 0.45) {
      emotion = 'Sad';
      confidence = frownScore.clamp(0.0, 1.0);
    } else if (stressScore > 0.78 && smile < 0.3) {
      emotion = 'Stressed';
      confidence = stressScore.clamp(0.0, 1.0);
    } else if (tirednessScore > 0.55) {
      emotion = 'Tired';
      confidence = tirednessScore.clamp(0.0, 1.0);
    }

    return EmotionResult(
      emotion: emotion,
      confidence: confidence,
      smile: smile,
      frown: frownScore,
      stress: stressScore,
      tiredness: tirednessScore,
    );
  }

  double _detectFrown(Face face) {
    final upperLipTop = face.contours[FaceContourType.upperLipTop];
    final lowerLipBottom = face.contours[FaceContourType.lowerLipBottom];
    if (upperLipTop == null ||
        upperLipTop.points.length < 5 ||
        lowerLipBottom == null ||
        lowerLipBottom.points.length < 5) {
      return 0.0;
    }

    final leftCorner = upperLipTop.points.first;
    final rightCorner = upperLipTop.points.last;
    final upperCenter = upperLipTop.points[upperLipTop.points.length ~/ 2];
    final lowerCenter = lowerLipBottom.points[lowerLipBottom.points.length ~/ 2];

    final mouthWidth = (rightCorner.x - leftCorner.x).abs().toDouble();
    final mouthHeight = (lowerCenter.y - upperCenter.y).abs().toDouble();
    if (mouthWidth < 10 || mouthHeight < 1) {
      return 0.0;
    }

    // Positive when corners are lower than the upper lip center (frown shape).
    final cornerAvgY = (leftCorner.y + rightCorner.y) / 2.0;
    final upperCurvature = cornerAvgY - upperCenter.y;
    final normalized = upperCurvature / mouthHeight;
    final frownScore = (normalized - 0.15) / 0.9;
    return frownScore.clamp(0.0, 1.0);
  }

  double _detectEyebrowRaise(Face face) {
    final leftEyebrow = face.contours[FaceContourType.leftEyebrowTop];
    final rightEyebrow = face.contours[FaceContourType.rightEyebrowTop];
    final leftEye = face.contours[FaceContourType.leftEye];
    final rightEye = face.contours[FaceContourType.rightEye];
    final noseBridge = face.contours[FaceContourType.noseBridge];

    if (leftEyebrow == null ||
        rightEyebrow == null ||
        leftEye == null ||
        rightEye == null ||
        noseBridge == null ||
        noseBridge.points.length < 2) {
      return 0.0;
    }

    final leftBrowCenterY = leftEyebrow.points[leftEyebrow.points.length ~/ 2].y.toDouble();
    final rightBrowCenterY = rightEyebrow.points[rightEyebrow.points.length ~/ 2].y.toDouble();
    final avgBrowY = (leftBrowCenterY + rightBrowCenterY) / 2.0;

    final leftEyeCenterY = leftEye.points[leftEye.points.length ~/ 2].y.toDouble();
    final rightEyeCenterY = rightEye.points[rightEye.points.length ~/ 2].y.toDouble();
    final avgEyeY = (leftEyeCenterY + rightEyeCenterY) / 2.0;

    final noseTop = noseBridge.points.first;
    final noseBottom = noseBridge.points.last;
    final noseBridgeLength = (noseBottom.y - noseTop.y).abs().toDouble();
    if (noseBridgeLength < 1.0) {
      return 0.0;
    }

    final browToEyeDistance = (avgEyeY - avgBrowY) / noseBridgeLength;
    final raiseScore = (browToEyeDistance - 0.4) * 2.5;

    return raiseScore.clamp(0.0, 1.0);
  }

  double _detectTiredness(double leftEyeOpen, double rightEyeOpen) {
    final avgEyeOpen = (leftEyeOpen + rightEyeOpen) / 2.0;
    return 1.0 - avgEyeOpen;
  }

  void dispose() {
    faceDetector.close();
  }
}
