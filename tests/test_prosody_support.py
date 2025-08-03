import unittest
import pytest
from unittest.mock import Mock, patch


class TestProsodySupport(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures for prosody support tests."""
        self.test_transcript_simple = """Hello <prosody rate="0.85" pitch="-1.0">this is with prosody</prosody> tags."""
        self.test_transcript_complex = """
        <Person1>
        <prosody rate="slow" pitch="-2st" volume="soft">
        This is a test with multiple prosody attributes.
        </prosody>
        </Person1>
        """

    def test_base_tts_provider_includes_prosody(self):
        """Test that the base TTS provider includes prosody in supported SSML tags."""
        from podcastfy.tts.base import TTSProvider
        
        # Check that prosody is in the common SSML tags
        common_tags = TTSProvider.COMMON_SSML_TAGS
        self.assertIn('prosody', common_tags, "prosody should be in COMMON_SSML_TAGS")

    def test_prosody_tag_cleaning_preservation(self):
        """Test that prosody tags are preserved during text cleaning."""
        from podcastfy.tts.base import TTSProvider
        
        # Create a mock implementation to test the cleaning function
        class MockTTSProvider(TTSProvider):
            def generate_audio(self, text, voice, model, voice2=None):
                return b"mock_audio"
        
        provider = MockTTSProvider()
        
        # Clean the transcript
        supported_tags = provider.get_supported_tags()
        cleaned = provider.clean_tss_markup(self.test_transcript_simple, supported_tags=supported_tags)
        
        # Verify prosody tags are preserved
        self.assertIn('<prosody rate="0.85" pitch="-1.0">', cleaned, 
                     "Prosody opening tags with rate and pitch should be preserved")
        self.assertIn('</prosody>', cleaned, 
                     "Prosody closing tags should be preserved")

    @patch('podcastfy.tts.providers.edge.edge_tts')
    def test_edge_tts_prosody_support(self, mock_edge_tts):
        """Test that Edge TTS provider supports prosody tags."""
        from podcastfy.tts.providers.edge import EdgeTTS
        
        # Mock the edge_tts module
        mock_edge_tts.Communicate = Mock()
        
        provider = EdgeTTS()
        supported_tags = provider.get_supported_tags()
        
        # Verify prosody is supported
        self.assertIn('prosody', supported_tags, 
                     "Edge TTS should support prosody tags")

    def test_openai_tts_prosody_support(self):
        """Test that OpenAI TTS provider includes prosody in its supported tags."""
        try:
            from podcastfy.tts.providers.openai import OpenAITTS
            
            # Check provider-specific tags include prosody
            provider_tags = OpenAITTS.PROVIDER_SSML_TAGS
            self.assertIn('prosody', provider_tags, 
                         "OpenAI TTS should support prosody tags")
        except ImportError:
            self.skipTest("OpenAI package not available")

    def test_gemini_tts_prosody_support(self):
        """Test that Gemini TTS provider supports prosody tags."""
        try:
            with patch('podcastfy.tts.providers.gemini.texttospeech_v1beta1'):
                from podcastfy.tts.providers.gemini import GeminiTTS
                
                # Create provider without API key for testing
                provider = GeminiTTS()
                supported_tags = provider.get_supported_tags()
                
                # Verify prosody is supported
                self.assertIn('prosody', supported_tags, 
                             "Gemini TTS should support prosody tags")
        except ImportError:
            self.skipTest("Google Cloud TTS package not available")

    def test_geminimulti_tts_prosody_support(self):
        """Test that Gemini Multi TTS provider supports prosody tags."""
        try:
            with patch('podcastfy.tts.providers.geminimulti.texttospeech_v1beta1'):
                from podcastfy.tts.providers.geminimulti import GeminiMultiTTS
                
                # Create provider without API key for testing
                provider = GeminiMultiTTS()
                supported_tags = provider.get_supported_tags()
                
                # Verify prosody is supported
                self.assertIn('prosody', supported_tags, 
                             "Gemini Multi TTS should support prosody tags")
        except ImportError:
            self.skipTest("Google Cloud TTS package not available")

    def test_prosody_with_multiple_attributes(self):
        """Test prosody tags with multiple attributes are handled correctly."""
        from podcastfy.tts.base import TTSProvider
        
        class MockTTSProvider(TTSProvider):
            def generate_audio(self, text, voice, model, voice2=None):
                return b"mock_audio"
        
        provider = MockTTSProvider()
        
        # Clean the transcript with complex prosody tags
        supported_tags = provider.get_supported_tags()
        cleaned = provider.clean_tss_markup(self.test_transcript_complex, supported_tags=supported_tags)
        
        # Verify prosody tags with multiple attributes are preserved
        self.assertIn('<prosody rate="slow" pitch="-2st" volume="soft">', cleaned,
                     "Prosody tags with multiple attributes should be preserved")


if __name__ == '__main__':
    unittest.main()
