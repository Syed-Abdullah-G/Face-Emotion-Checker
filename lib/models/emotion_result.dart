class EmotionResult {
  const EmotionResult({
    required this.emotion,
    required this.confidence,
    required this.smile,
    required this.frown,
    required this.stress,
    required this.tiredness,
  });

  final String emotion;
  final double confidence;
  final double smile;
  final double frown;
  final double stress;
  final double tiredness;
}
