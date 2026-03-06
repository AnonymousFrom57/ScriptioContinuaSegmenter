"""Generate synthetic noise in a given input dataset.
The possible tunable parameters are:
 - Substitution rate
 - Deletion rate
 - Addition rate
 """

import random
from typing import Optional


class SyntheticNoiseGenerator:
    """Class aiming at creating synthetic noise."""

    def __init__(self,
                 substitution_rate: float,
                 deletion_rate: float,
                 addition_rate: float,
                 alphabet: Optional[str] = None,
                 seed: Optional[int] = None) -> None:
        """Constructor of the class for synthetic noise generation.

        Args:
            substitution_rate (float): The rate of letter substitutions.
                Substitution rate is assumed to be uniform.
            deletion_rate (float): The rate of letter deletion.
            addition_rate (float): The rate of letter addition.
            alphabet (Optional[str]): The alphabet to use for substitutions
                and additions. If None, inferred from input text.
            seed (Optional[int]): Random seed for reproducibility.
        """
        if not (0 <= substitution_rate <= 1):
            raise ValueError("substitution_rate must be between 0 and 1")
        if not (0 <= deletion_rate <= 1):
            raise ValueError("deletion_rate must be between 0 and 1")
        if not (0 <= addition_rate <= 1):
            raise ValueError("addition_rate must be between 0 and 1")

        self.substitution_rate = substitution_rate
        self.deletion_rate = deletion_rate
        self.addition_rate = addition_rate
        self.alphabet = alphabet
        self.rng = random.Random(seed)

    def _get_alphabet(self, text: str) -> list[str]:
        """Get the alphabet to use for noise generation.

        Args:
            text (str): The input text to infer alphabet from if needed.

        Returns:
            list[str]: List of unique characters to use as alphabet.
        """
        if self.alphabet is not None:
            return list(self.alphabet)
        return list(set(text))

    def _substitute(self, char: str, alphabet: list[str]) -> str:
        """Substitute a character with another from the alphabet.

        Args:
            char (str): The character to substitute.
            alphabet (list[str]): Available characters for substitution.

        Returns:
            str: A different character from the alphabet.
        """
        if len(alphabet) <= 1:
            return char
        candidates = [c for c in alphabet if c != char]
        return self.rng.choice(candidates)

    def _random_char(self, alphabet: list[str]) -> str:
        """Get a random character from the alphabet.

        Args:
            alphabet (list[str]): Available characters.

        Returns:
            str: A random character from the alphabet.
        """
        return self.rng.choice(alphabet)

    def generate(self, text: str) -> str:
        """Generate a new text presenting synthetic noise.

        Applies noise operations in order: deletion, substitution, addition.
        Each character is independently subject to each operation based on
        the configured rates.

        Args:
            text (str): The input text to add noise to.

        Returns:
            str: The text with synthetic noise applied.
        """
        if not text:
            return text

        alphabet = self._get_alphabet(text)
        if not alphabet:
            return text

        result = []

        for char in text:
            # Deletion: skip this character
            if self.rng.random() < self.deletion_rate:
                continue

            # Substitution: replace with another character
            if self.rng.random() < self.substitution_rate:
                char = self._substitute(char, alphabet)

            result.append(char)

            # Addition: insert a random character after
            if self.rng.random() < self.addition_rate:
                result.append(self._random_char(alphabet))

        return "".join(result)
