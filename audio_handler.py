"""
Audio handler for text-to-speech with realistic human voice.
Uses multiple TTS options with fallbacks.
"""

import os
from pathlib import Path
import tempfile

# Try multiple TTS libraries in order of preference
TTS_AVAILABLE = []

# Option 1: gTTS (Google Text-to-Speech) - Simple but effective
try:
    from gtts import gTTS
    TTS_AVAILABLE.append('gtts')
except ImportError:
    pass

# Option 2: pyttsx3 - Offline TTS
try:
    import pyttsx3
    TTS_AVAILABLE.append('pyttsx3')
except ImportError:
    pass

# Option 3: Edge TTS - High quality, realistic voices
try:
    import edge_tts
    import asyncio
    TTS_AVAILABLE.append('edge-tts')
except ImportError:
    pass

print(f"Available TTS engines: {TTS_AVAILABLE}")

# Voice settings for different modes
VOICE_CONFIGS = {
    "🔥 Roast Mode": {
        "rate": 160,  # Faster, more aggressive
        "volume": 0.95,
        "voice_name": "en-US-GuyNeural",  # Male voice for roasting
        "pitch": "+0Hz"
    },
    "💡 Constructive Mode": {
        "rate": 140,  # Moderate, clear
        "volume": 0.9,
        "voice_name": "en-US-JennyNeural",  # Female voice, professional
        "pitch": "+0Hz"
    },
    "Normal": {
        "rate": 150,
        "volume": 0.9,
        "voice_name": "en-US-AriaNeural",  # Neutral, friendly
        "pitch": "+0Hz"
    }
}

def clean_text_for_speech(text):
    """Clean text to make it more speech-friendly."""
    import re
    
    # Remove markdown formatting
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove bold
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Remove italic
    text = re.sub(r'#{1,6}\s+', '', text)  # Remove headers
    
    # Remove emojis (they don't read well)
    text = re.sub(r'[🔥💡💀🌶️📊⚠️✅❌🎯💬]', '', text)
    
    # Remove special formatting
    text = re.sub(r'---+', '', text)
    text = re.sub(r'\n\n+', '. ', text)
    
    # Limit length for TTS (max ~500 words)
    words = text.split()
    if len(words) > 500:
        text = ' '.join(words[:500]) + "... See full response in text."
    
    return text.strip()

def text_to_speech_edge_tts(text, output_path, mode="Normal"):
    """
    Generate speech using Edge TTS (highest quality, realistic).
    """
    import asyncio
    import edge_tts
    
    config = VOICE_CONFIGS.get(mode, VOICE_CONFIGS["Normal"])
    voice = config["voice_name"]
    rate = f"+{config['rate'] - 150}%"  # Relative to default 150
    
    async def _generate():
        communicate = edge_tts.Communicate(text, voice, rate=rate)
        await communicate.save(output_path)
    
    # Run async function
    try:
        asyncio.run(_generate())
        return output_path
    except Exception as e:
        print(f"Edge TTS failed: {e}")
        return None

def text_to_speech_gtts(text, output_path, mode="Normal"):
    """
    Generate speech using Google TTS (good quality, requires internet).
    """
    try:
        # gTTS doesn't support rate/pitch control, but it's high quality
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(output_path)
        return output_path
    except Exception as e:
        print(f"gTTS failed: {e}")
        return None

def text_to_speech_pyttsx3(text, output_path, mode="Normal"):
    """
    Generate speech using pyttsx3 (offline, lower quality).
    """
    try:
        import pyttsx3
        engine = pyttsx3.init()
        
        config = VOICE_CONFIGS.get(mode, VOICE_CONFIGS["Normal"])
        
        # Set properties
        engine.setProperty('rate', config['rate'])
        engine.setProperty('volume', config['volume'])
        
        # Try to set voice (male for roast, female for constructive)
        voices = engine.getProperty('voices')
        if mode == "🔥 Roast Mode" and len(voices) > 0:
            engine.setProperty('voice', voices[0].id)  # Usually male
        elif len(voices) > 1:
            engine.setProperty('voice', voices[1].id)  # Usually female
        
        # Save to file
        engine.save_to_file(text, output_path)
        engine.runAndWait()
        
        return output_path
    except Exception as e:
        print(f"pyttsx3 failed: {e}")
        return None

def text_to_speech(text, mode="Normal"):
    """
    Convert text to speech using the best available method.
    
    Args:
        text: Text to convert to speech
        mode: Feedback mode for voice customization
        
    Returns:
        str: Path to generated audio file, or None if failed
    """
    
    if not TTS_AVAILABLE:
        print("⚠️ No TTS libraries available. Install one of: edge-tts, gtts, pyttsx3")
        return None
    
    # Clean text for speech
    cleaned_text = clean_text_for_speech(text)
    
    if len(cleaned_text) < 10:
        print("Text too short for TTS")
        return None
    
    # Create output path
    output_dir = Path("audio_cache")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"response_{hash(cleaned_text)}.mp3"
    
    # Check cache
    if output_path.exists():
        print(f"Using cached audio: {output_path}")
        return str(output_path)
    
    print(f"Generating speech with {TTS_AVAILABLE[0]}...")
    
    # Try each TTS method in order of preference
    result = None
    
    if 'edge-tts' in TTS_AVAILABLE:
        result = text_to_speech_edge_tts(cleaned_text, str(output_path), mode)
    
    if result is None and 'gtts' in TTS_AVAILABLE:
        result = text_to_speech_gtts(cleaned_text, str(output_path), mode)
    
    if result is None and 'pyttsx3' in TTS_AVAILABLE:
        result = text_to_speech_pyttsx3(cleaned_text, str(output_path), mode)
    
    if result:
        print(f"✅ Audio generated: {result}")
    else:
        print("❌ All TTS methods failed")
    
    return result

def play_audio(audio_path):
    """
    Play audio file (for testing).
    Note: In Streamlit, audio is played via st.audio() widget.
    """
    try:
        import pygame
        pygame.mixer.init()
        pygame.mixer.music.load(audio_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
    except ImportError:
        print("pygame not available for audio playback")
    except Exception as e:
        print(f"Audio playback error: {e}")

def get_available_voices():
    """Get list of available voice engines."""
    return TTS_AVAILABLE

# Test function
if __name__ == "__main__":
    print("Testing TTS Audio Handler")
    print("=" * 60)
    
    test_texts = {
        "🔥 Roast Mode": "Your resume is terrible. Where are the metrics? Did you even do anything?",
        "💡 Constructive Mode": "Let's improve your resume. Focus on quantifiable achievements and strong action verbs.",
        "Normal": "Your resume shows good experience. Consider adding more specific examples."
    }
    
    for mode, text in test_texts.items():
        print(f"\nTesting {mode}...")
        audio_path = text_to_speech(text, mode=mode)
        if audio_path:
            print(f"✅ Generated: {audio_path}")
        else:
            print(f"❌ Failed")
    
    print("\n" + "=" * 60)
    print("Available engines:", get_available_voices())
    print("\nFor best quality, install: pip install edge-tts")
    print("For basic offline: pip install pyttsx3")
    print("For simple cloud: pip install gtts")
