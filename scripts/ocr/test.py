from generate_controlled_noise import SyntheticNoiseGenerator
from generate_learned_noise import LearntNoiseGenerator

test_text = "this is a sample sentence to corrupt"

# --- Controlled Noise Generator ---
print("=== Controlled Noise Generator ===")
controlled_generator = SyntheticNoiseGenerator(
    substitution_rate=0.05,
    deletion_rate=0.02,
    addition_rate=0.02,
    seed=42,
)
controlled_output = controlled_generator.generate(test_text)
print(f"Original:   {test_text}")
print(f"Controlled: {controlled_output}")

# --- Learned Noise Generator ---
print("\n=== Learned Noise Generator ===")

# Sample aligned text pairs (ground truth, noisy OCR output)
ground_truth = [
    "the quick brown fox jumps over the lazy dog",
    "hello world this is a test",
    "ancient manuscripts contain wisdom",
]
noisy_texts = [
    "tbe quiok brown fox jumsp over teh laaa dog",
    "hallo warld thls is a tset",
    "ancjent manuscrlpts contain wlsdom",
]

# Create generator from aligned texts
learned_generator = LearntNoiseGenerator.from_aligned_texts(
    ground_truth=ground_truth,
    noisy_texts=noisy_texts,
    target_cer=0.05,
    target_wer=1,
)

learned_output = learned_generator.generate(test_text)
print(f"Original: {test_text}")
print(f"Learned:  {learned_output}")

# Optionally save distributions for later reuse
# learned_generator.save_distributions("learned_distributions.json")
