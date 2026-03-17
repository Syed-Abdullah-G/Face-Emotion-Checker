import 'dart:async';
import 'dart:io';
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import 'models/emotion_result.dart';
import 'services/emotion_analyzer.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const FaceConditionApp());
}

class FaceConditionApp extends StatelessWidget {
  const FaceConditionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Face Condition Analyzer',
      theme: ThemeData(
        brightness: Brightness.dark,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF10B981),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: const FaceAnalyzerPage(),
    );
  }
}

enum LightingState { dim, balanced, bright }

class FaceAnalyzerPage extends StatefulWidget {
  const FaceAnalyzerPage({super.key});

  @override
  State<FaceAnalyzerPage> createState() => _FaceAnalyzerPageState();
}

class _FaceAnalyzerPageState extends State<FaceAnalyzerPage> {
  CameraController? _cameraController;
  final EmotionAnalyzer _emotionAnalyzer = EmotionAnalyzer();

  bool _isInitializing = true;
  bool _isProcessingFrame = false;
  String? _errorMessage;

  String _condition = 'Searching for a face...';
  String _details = 'Please face the camera.';
  LightingState _lighting = LightingState.balanced;

  double _brightness = 0.5;
  String _stableEmotion = 'Neutral';
  String? _candidateEmotion;
  int _candidateEmotionFrames = 0;

  DateTime _lastUiUpdate = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime _lastExposureUpdate = DateTime.fromMillisecondsSinceEpoch(0);

  double _minExposureOffset = 0;
  double _maxExposureOffset = 0;
  double _currentExposureOffset = 0;

  @override
  void initState() {
    super.initState();
    _initialize();
  }

  Future<void> _initialize() async {
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        setState(() {
          _errorMessage = 'No camera found on this device.';
          _isInitializing = false;
        });
        return;
      }

      final frontCamera = cameras.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.front,
        orElse: () => cameras.first,
      );

      final controller = CameraController(
        frontCamera,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup:
        Platform.isIOS ? ImageFormatGroup.bgra8888 : ImageFormatGroup.nv21,
      );

      await controller.initialize();
      await controller.setExposureMode(ExposureMode.auto);
      _minExposureOffset = await controller.getMinExposureOffset();
      _maxExposureOffset = await controller.getMaxExposureOffset();

      _cameraController = controller;

      await controller.startImageStream(_processCameraImage);
      setState(() {
        _isInitializing = false;
      });
    } catch (e) {
      setState(() {
        _errorMessage = 'Initialization failed: $e';
        _isInitializing = false;
      });
    }
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (_isProcessingFrame || _cameraController == null) {
      return;
    }

    final now = DateTime.now();
    if (now.difference(_lastUiUpdate).inMilliseconds < 90) {
      return;
    }

    _isProcessingFrame = true;

    try {
      final lightingValue = _estimateBrightnessFromImage(image);
      final lightingState = _classifyLighting(lightingValue);

      await _autoAdjustExposure(lightingState, now);

      final inputImage = _toInputImage(image, _cameraController!.description);
      if (inputImage == null) {
        return;
      }

      final faces = await _emotionAnalyzer.faceDetector.processImage(inputImage);

      if (!mounted) {
        return;
      }

      _lastUiUpdate = now;

      if (faces.isEmpty) {
        setState(() {
          _lighting = lightingState;
          _brightness = lightingValue;
          _condition = 'No face detected';
          _details = 'Move closer and keep your face centered.';
          _stableEmotion = 'Neutral';
          _candidateEmotion = null;
          _candidateEmotionFrames = 0;
        });
        return;
      }

      final face = faces.first;
      final emotionResult = _emotionAnalyzer.analyze(face);
      final displayedEmotion = _stabilizeEmotion(emotionResult.emotion);

      setState(() {
        _lighting = lightingState;
        _brightness = lightingValue;
        _condition = displayedEmotion;
        _details = _detailsForEmotion(emotionResult, displayedEmotion: displayedEmotion);
      });
    } catch (e) {
      if (!mounted) {
        return;
      }
      setState(() {
        _errorMessage = 'Frame processing error: $e';
      });
    } finally {
      _isProcessingFrame = false;
    }
  }

  Future<void> _autoAdjustExposure(LightingState lightingState, DateTime now) async {
    if (_cameraController == null) {
      return;
    }

    if (now.difference(_lastExposureUpdate).inMilliseconds < 800) {
      return;
    }

    _lastExposureUpdate = now;

    final targetOffset = switch (lightingState) {
      LightingState.dim => 0.7,
      LightingState.bright => -0.7,
      LightingState.balanced => 0.0,
    };

    final bounded = targetOffset.clamp(_minExposureOffset, _maxExposureOffset);
    if ((bounded - _currentExposureOffset).abs() < 0.1) {
      return;
    }

    try {
      await _cameraController!.setExposureOffset(bounded);
      _currentExposureOffset = bounded;
    } catch (_) {
      // Exposure offset support differs by device; ignore if unavailable.
    }
  }

  InputImage? _toInputImage(CameraImage image, CameraDescription camera) {
    if (_cameraController == null) {
      return null;
    }

    final rotation = _inputImageRotation(camera);
    if (rotation == null) {
      return null;
    }

    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (format == null) {
      return null;
    }

    if (Platform.isAndroid) {
      if (format != InputImageFormat.nv21 || image.planes.length != 1) {
        return null;
      }
    } else if (Platform.isIOS) {
      if (format != InputImageFormat.bgra8888 || image.planes.length != 1) {
        return null;
      }
    }

    final bytes = image.planes.first.bytes;
    final metadata = InputImageMetadata(
      size: Size(image.width.toDouble(), image.height.toDouble()),
      rotation: rotation,
      format: format,
      bytesPerRow: image.planes.first.bytesPerRow,
    );

    return InputImage.fromBytes(bytes: bytes, metadata: metadata);
  }

  InputImageRotation? _inputImageRotation(CameraDescription camera) {
    final controller = _cameraController;
    if (controller == null) {
      return null;
    }

    if (Platform.isIOS) {
      return InputImageRotationValue.fromRawValue(camera.sensorOrientation);
    }

    final orientationDegrees = switch (controller.value.deviceOrientation) {
      DeviceOrientation.portraitUp => 0,
      DeviceOrientation.landscapeLeft => 90,
      DeviceOrientation.portraitDown => 180,
      DeviceOrientation.landscapeRight => 270,
    };

    var rotationCompensation =
        (camera.sensorOrientation + orientationDegrees) % 360;
    if (camera.lensDirection == CameraLensDirection.back) {
      rotationCompensation =
          (camera.sensorOrientation - orientationDegrees + 360) % 360;
    }

    return InputImageRotationValue.fromRawValue(rotationCompensation);
  }

  double _estimateBrightnessFromImage(CameraImage image) {
    final bytes = image.planes.first.bytes;
    if (bytes.isEmpty) {
      return 0.5;
    }

    const stride = 16;
    var total = 0.0;
    var count = 0;

    for (var i = 0; i < bytes.length; i += stride) {
      total += bytes[i];
      count++;
    }

    return (total / math.max(1, count)) / 255.0;
  }

  LightingState _classifyLighting(double brightness) {
    if (brightness < 0.24) {
      return LightingState.dim;
    }
    if (brightness > 0.82) {
      return LightingState.bright;
    }
    return LightingState.balanced;
  }

  String _stabilizeEmotion(String predictedEmotion) {
    if (predictedEmotion == _stableEmotion) {
      _candidateEmotion = null;
      _candidateEmotionFrames = 0;
      return _stableEmotion;
    }

    if (_candidateEmotion == predictedEmotion) {
      _candidateEmotionFrames++;
    } else {
      _candidateEmotion = predictedEmotion;
      _candidateEmotionFrames = 1;
    }

    final requiredFrames = _requiredFramesForSwitch(
      from: _stableEmotion,
      to: predictedEmotion,
    );

    if (_candidateEmotionFrames >= requiredFrames) {
      _stableEmotion = predictedEmotion;
      _candidateEmotion = null;
      _candidateEmotionFrames = 0;
    }

    return _stableEmotion;
  }

  int _requiredFramesForSwitch({required String from, required String to}) {
    if (from == 'Happy' && to == 'Neutral') {
      return 5;
    }
    if (to == 'Happy') {
      return 2;
    }
    return 3;
  }

  String _detailsForEmotion(
    EmotionResult emotionResult, {
    required String displayedEmotion,
  }) {
    final confidencePct = (emotionResult.confidence * 100).toStringAsFixed(0);
    if (displayedEmotion != emotionResult.emotion) {
      return '$displayedEmotion (stabilizing...)';
    }
    return '$displayedEmotion confidence: $confidencePct%';
  }

  String _lightingText(LightingState state) {
    return switch (state) {
      LightingState.dim => 'Lighting: Dim',
      LightingState.bright => 'Lighting: Bright',
      LightingState.balanced => 'Lighting: Balanced',
    };
  }

  Color _lightingColor(LightingState state) {
    return switch (state) {
      LightingState.dim => Colors.orangeAccent,
      LightingState.bright => Colors.amberAccent,
      LightingState.balanced => Colors.lightGreenAccent,
    };
  }

  @override
  void dispose() {
    final controller = _cameraController;
    if (controller != null) {
      controller.stopImageStream();
      controller.dispose();
    }
    _emotionAnalyzer.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_isInitializing) {
      return const Scaffold(
        body: Center(child: CircularProgressIndicator()),
      );
    }

    if (_errorMessage != null) {
      return Scaffold(
        body: Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Text(
              _errorMessage!,
              textAlign: TextAlign.center,
            ),
          ),
        ),
      );
    }

    return Scaffold(
      body: Stack(
        fit: StackFit.expand,
        children: [
          if (_cameraController != null)
            CameraPreview(_cameraController!)
          else
            const ColoredBox(color: Colors.black),
          DecoratedBox(
            decoration: BoxDecoration(
              gradient: LinearGradient(
                begin: Alignment.topCenter,
                end: Alignment.bottomCenter,
                colors: [
                  Colors.black.withValues(alpha: 0.68),
                  Colors.transparent,
                  Colors.black.withValues(alpha: 0.8),
                ],
              ),
            ),
          ),
          SafeArea(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Face Condition Detector',
                    style: Theme.of(context).textTheme.titleLarge?.copyWith(
                      fontWeight: FontWeight.w700,
                      letterSpacing: 0.3,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    '😊 Happy  😴 Tired  😰 Stressed  😢 Sad',
                    style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                      color: Colors.white70,
                    ),
                  ),
                  const SizedBox(height: 8),
                  _infoChip(
                    title: _condition,
                    subtitle: _details,
                    color: Colors.cyanAccent,
                  ),
                  const SizedBox(height: 8),
                  _infoChip(
                    title: _lightingText(_lighting),
                    subtitle:
                        'Brightness ${(100 * _brightness).toStringAsFixed(0)}%',
                    color: _lightingColor(_lighting),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _infoChip({
    required String title,
    required String subtitle,
    required Color color,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.4),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: color.withValues(alpha: 0.7)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            title,
            style: const TextStyle(
              fontSize: 16,
              fontWeight: FontWeight.w700,
            ),
          ),
          const SizedBox(height: 2),
          Text(
            subtitle,
            style: const TextStyle(fontSize: 13),
          ),
        ],
      ),
    );
  }


}
