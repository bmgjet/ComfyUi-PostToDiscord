import os
import sys
import subprocess

def install_dependencies():
    required = {
        "requests": "requests>=2.28.0",
        "numpy": "numpy>=1.24.0",
        "PIL": "Pillow>=9.0.0",
        "torch": "torch"
    }

    missing = []

    for module, pip_name in required.items():
        try:
            __import__(module)
        except ModuleNotFoundError:
            missing.append(pip_name)

    if not missing:
        print("[PostToDiscord] Core dependencies already present.")
        return

    print(f"[PostToDiscord] Installing missing dependencies: {missing}")

    req_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")

    try:
        if os.path.exists(req_file):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", req_file])
        else:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
    except subprocess.CalledProcessError as e:
        print("[PostToDiscord] Dependency installation failed:", e)
        raise

install_dependencies()
import io
import time
import json
import tempfile
import shutil
import wave
import platform
import requests
import numpy as np
import torch
from PIL import Image
from urllib.request import urlretrieve

try:
    from comfy import utils
except ImportError:
    utils = None
    print("[PostToDiscord] comfy not found – running in standalone mode.")


class PostToDiscordNode:
    """
    ComfyUI custom node to post generated images/audio to Discord webhook.

    Improvements:
    - Bot name set to "ComfyUi" by default
    - Rich embed with extensive file metadata
    - Fixed MP4 encoding for Discord compatibility
    - Supports images, audio, and video with detailed info

    Logic:
    - If image is null or empty → make mp3 (from audio if provided)
    - If only 1 image → make png
    - Otherwise → make mp4
    - Uses file size limiting logic similar to SaveImageMP4
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "DiscordWebHook": ("STRING", {
                    "multiline": False,
                    "placeholder": "https://discord.com/api/webhooks/...",
                    "password": True
                }),
                "Username": ("STRING", {
                    "default": "ComfyUi",
                    "multiline": False
                }),
                "Prompt": ("STRING", {
                    "multiline": True,
                    "placeholder": "Enter prompt..."
                }),
                "Negative": ("STRING", {
                    "multiline": True,
                    "default": ""
                }),
                "FileSizeLimit": ("INT", {
                    "default": 10,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "display": "number"
                }),
                "FPS": ("FLOAT", {
                    "default": 24.0,
                    "min": 1.0,
                    "max": 60.0,
                    "step": 0.1
                }),
            },
            "optional": {
                "Image": ("IMAGE",),
                "Audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("STRING")
    RETURN_NAMES = ("Message")
    FUNCTION = "post_to_discord"
    OUTPUT_NODE = True
    CATEGORY = "bmgjet/discord"
    DEFAULT_FILE_SIZE_LIMIT_MB = 10
    DISCORD_MAX_FILE_SIZE_MB = 50  #

    def get_model_dir(self, *sub):
        """Get the models directory path."""
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        path = os.path.join(base_dir, *sub)
        os.makedirs(path, exist_ok=True)
        return path

    def ensure_pngquant(self):
        """Ensure pngquant is available, download if needed."""
        models_dir = self.get_model_dir("pngquant")
        os.makedirs(models_dir, exist_ok=True)
        system = platform.system().lower()
        if system == "windows":
            exe_name = "pngquant.exe"
            url = "https://github.com/bmgjet/Ai_Models_Downloads/raw/refs/heads/main/pngquant.exe"
        else:
            exe_name = "pngquant"
            url = "https://github.com/bmgjet/Ai_Models_Downloads/raw/refs/heads/main/pngquant"
        pngquant_path = os.path.join(models_dir, exe_name)
        if not os.path.exists(pngquant_path):
            print("[PostToDiscord] Downloading pngquant")
            urlretrieve(url, pngquant_path)
            os.chmod(pngquant_path, 0o755)
            print("[PostToDiscord] pngquant ready")
        return pngquant_path

    def post_to_discord(self, DiscordWebHook, Username, Prompt, Negative, FileSizeLimit, FPS, Image=None, Audio=None):
        """
        Main entry point for posting to Discord.

        Args:
            DiscordWebHook: Discord webhook URL
            Username: Username to display in embed (defaults to ComfyUi)
            Prompt: Positive prompt used
            Negative: Negative prompt used
            FileSizeLimit: Maximum file size in MB
            FPS: Frames per second for video
            Image: Image tensor (optional)
            Audio: Audio data (optional)
        """
        output_message = ""
        bot_username = "ComfyUi"

        try:
            width = 0
            height = 0
            num_frames = 0
            if Image is not None and isinstance(Image, torch.Tensor) and Image.shape[0] > 0:
                img = Image[0]
                if img.shape[0] == 3:
                    _, height, width = img.shape
                elif img.shape[2] == 3:
                    height, width, _ = img.shape
                width = int(width)
                height = int(height)
                num_frames = Image.shape[0] if len(Image.shape) > 3 else 1

            audio_duration = 0
            audio_bitrate = 0
            audio_sample_rate = 0
            has_audio = False
            if Audio is not None:
                audio_info = self._get_audio_info(Audio)
                audio_duration = audio_info['duration']
                audio_bitrate = audio_info['bitrate']
                audio_sample_rate = audio_info['sample_rate']
                has_audio = audio_info['has_audio']

            output_format, output_path, file_size = self._prepare_output(Image, Audio, FileSizeLimit, FPS)
            if output_format is None:
                print("[PostToDiscord] No image or audio provided. Nothing to post.")
                return (output_message)

            video_duration = 0
            video_fps = 0
            video_codec = ""
            if output_format == "mp4":
                video_info = self._get_video_info(output_path)
                video_duration = video_info['duration']
                video_fps = video_info['fps']
                video_codec = video_info['codec']

            print(f"[PostToDiscord] Prepared {output_format} file: {output_path} ({file_size / (1024*1024):.2f}MB)")
            size_str = f"{width}x{height}" if width > 0 and height > 0 else "N/A"
            filename = os.path.basename(output_path) if output_path else "Unknown"
            embed_data = self._prepare_embed(
                prompt=Prompt,
                negative=Negative,
                size_str=size_str,
                output_format=output_format,
                file_size=file_size,
                filename=filename,
                num_frames=num_frames,
                audio_duration=audio_duration,
                audio_bitrate=audio_bitrate,
                audio_sample_rate=audio_sample_rate,
                has_audio=has_audio,
                video_duration=video_duration,
                video_fps=video_fps,
                video_codec=video_codec,
                username=Username
            )

            if DiscordWebHook and DiscordWebHook.strip():
                self._post_to_webhook(DiscordWebHook, bot_username, embed_data, output_path, output_format)
                print(f"[PostToDiscord] Successfully posted to Discord as {bot_username}")
            else:
                print("[PostToDiscord] No webhook URL provided, skipping Discord post")

            output_message = json.dumps(embed_data)
            if DiscordWebHook and DiscordWebHook.strip():
                try:
                    if output_path and os.path.exists(output_path):
                        os.remove(output_path)
                except:
                    pass

            if Audio is not None:
                try:
                    temp_audio_path = self._get_audio_path(Audio)
                    if temp_audio_path and os.path.exists(temp_audio_path):
                        if 'tmp' in temp_audio_path or 'temp' in temp_audio_path:
                            pass
                except:
                    pass

            return (output_message)

        except Exception as e:
            import traceback
            print(f"[PostToDiscord] ERROR: {e}")
            print(traceback.format_exc())
            return (output_message)

    def _get_audio_info(self, audio):
        """Get comprehensive audio information."""
        info = {
            'duration': 0,
            'bitrate': 0,
            'sample_rate': 44100,
            'has_audio': False
        }

        if audio is None:
            return info

        try:
            audio_path = self._get_audio_path(audio)
            if audio_path and os.path.exists(audio_path):
                info['has_audio'] = True
                cmd = [
                    "ffprobe",
                    "-v", "error",
                    "-show_entries", "format=duration,bit_rate",
                    "-show_entries", "stream=sample_rate,codec_name",
                    "-of", "json",
                    audio_path
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if result.returncode == 0:
                    import json
                    data = json.loads(result.stdout)
                    if 'format' in data:
                        info['duration'] = float(data['format'].get('duration', 0))
                        info['bitrate'] = int(data['format'].get('bit_rate', 0))
                    if 'streams' in data:
                        for stream in data['streams']:
                            if stream.get('codec_type') == 'audio':
                                info['sample_rate'] = int(stream.get('sample_rate', 44100))

            if info['duration'] == 0 and hasattr(audio, 'duration'):
                info['duration'] = float(audio.duration)

            if info['duration'] == 0 and audio is not None:
                try:
                    audio_tensor, sample_rate = self._get_audio_info_from_tensor(audio)
                    if audio_tensor is not None:
                        if audio_tensor.ndim >= 1:
                            num_samples = audio_tensor.shape[-1] if audio_tensor.ndim > 0 else 0
                            info['duration'] = num_samples / sample_rate
                            info['sample_rate'] = sample_rate
                            info['has_audio'] = True
                except Exception as e:
                    print(f"[PostToDiscord] Warning: Could not extract audio tensor info: {e}")

        except Exception as e:
            print(f"[PostToDiscord] Warning: Could not get audio info: {e}")

        return info

    def _get_video_info(self, video_path):
        """Get comprehensive video information using ffprobe."""
        info = {
            'duration': 0,
            'fps': 0,
            'codec': '',
            'width': 0,
            'height': 0,
            'has_audio': False,
            'audio_codec': '',
            'audio_bitrate': 0
        }

        if not video_path or not os.path.exists(video_path):
            return info

        try:
            cmd = [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-show_entries", "stream=codec_name,codec_type,width,height,r_frame_rate,bit_rate",
                "-of", "json",
                video_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                import json
                data = json.loads(result.stdout)

                if 'format' in data:
                    info['duration'] = float(data['format'].get('duration', 0))

                if 'streams' in data:
                    for stream in data['streams']:
                        codec_type = stream.get('codec_type')
                        if codec_type == 'video':
                            info['codec'] = stream.get('codec_name', '')
                            info['width'] = stream.get('width', 0)
                            info['height'] = stream.get('height', 0)
                            fps_str = stream.get('r_frame_rate', '0/1')
                            if '/' in fps_str:
                                num, den = fps_str.split('/')
                                if float(den) > 0:
                                    info['fps'] = float(num) / float(den)
                            info['bitrate'] = int(stream.get('bit_rate', 0))
                        elif codec_type == 'audio':
                            info['has_audio'] = True
                            info['audio_codec'] = stream.get('codec_name', '')

        except Exception as e:
            print(f"[PostToDiscord] Warning: Could not get video info: {e}")

        return info

    def _prepare_output(self, Image, Audio, FileSizeLimit, FPS):
        """
        Determine output format and prepare the file.

        Returns: (format, file_path, file_size)
        """
        has_image = Image is not None and isinstance(Image, torch.Tensor) and Image.shape[0] > 0
        has_audio = Audio is not None

        if not has_image and not has_audio:
            return None, None, 0

        if not has_image:
            output_path = self._create_mp3(Audio, FileSizeLimit)
            file_size = os.path.getsize(output_path)
            return "mp3", output_path, file_size

        num_images = Image.shape[0] if has_image else 0

        if num_images == 1:
            output_path = self._create_png(Image, FileSizeLimit)
            file_size = os.path.getsize(output_path)
            return "png", output_path, file_size

        output_path = self._create_mp4_with_limit(Image, Audio, FileSizeLimit, FPS)
        file_size = os.path.getsize(output_path)
        return "mp4", output_path, file_size

    def _create_png(self, images, FileSizeLimit):
        """Create PNG from single image tensor with pngquant compression and file size limiting."""
        pngquant_path = self.ensure_pngquant()
        max_size_bytes = FileSizeLimit * 1024 * 1024
        timestamp = str(int(time.time()))
        rand = os.urandom(8).hex()
        filename = f"{timestamp}_{rand}.png"
        output_root = os.path.join(os.getcwd(), "ComfyUI", "output")
        os.makedirs(output_root, exist_ok=True)
        save_path = os.path.join(output_root, filename)
        image = images[0]
        img_np = np.clip(image.numpy(), 0, 1) * 255
        img_np = img_np.astype(np.uint8)
        if img_np.shape[0] == 3:
            img_np = np.transpose(img_np, (1, 2, 0))

        if img_np.ndim == 2:
            pil_img = Image.fromarray(img_np, mode="L")
        elif img_np.shape[2] == 3:
            pil_img = Image.fromarray(img_np, mode="RGB")
        elif img_np.shape[2] == 4:
            pil_img = Image.fromarray(img_np, mode="RGBA")
        else:
            raise ValueError(f"Unexpected image shape: {img_np.shape}")

        # Save to temp file first
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_in:
            tmp_in_path = tmp_in.name
        pil_img.save(tmp_in_path)
        quality_min = 65
        quality_max = 80

        tmp_out_path = tmp_in_path.replace(".png", "_out.png")

        try:
            cmd = [
                pngquant_path,
                f"--quality={quality_min}-{quality_max}",
                "--force",
                tmp_in_path,
                "--output",
                tmp_out_path
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=60)

            if os.path.exists(tmp_out_path):
                shutil.move(tmp_out_path, save_path)
            else:
                shutil.move(tmp_in_path, save_path)

            while os.path.getsize(save_path) > max_size_bytes:
                if quality_min <= 20:
                    print(f"[PostToDiscord] Warning: PNG still too large ({os.path.getsize(save_path) / (1024*1024):.2f}MB), using lowest quality")
                    break

                quality_min = max(20, quality_min - 10)
                quality_max = max(40, quality_max - 10)

                print(f"[PostToDiscord] PNG file too large ({os.path.getsize(save_path) / (1024*1024):.2f}MB). Re-compressing with quality {quality_min}-{quality_max}...")
                pil_img.save(tmp_in_path)
                cmd = [
                    pngquant_path,
                    f"--quality={quality_min}-{quality_max}",
                    "--force",
                    tmp_in_path,
                    "--output",
                    tmp_out_path
                ]
                result = subprocess.run(cmd, check=True, capture_output=True, timeout=60)

                if os.path.exists(tmp_out_path):
                    try:
                        os.remove(save_path)
                        shutil.move(tmp_out_path, save_path)
                    except:
                        pass

            print(f"[PostToDiscord] Saved PNG: {filename} ({os.path.getsize(save_path) / (1024*1024):.2f}MB)")

        except Exception as e:
            print(f"[PostToDiscord] pngquant failed, saving normal PNG. Error: {e}")
            pil_img.save(save_path)
        finally:
            try:
                if os.path.exists(tmp_in_path):
                    os.remove(tmp_in_path)
                if os.path.exists(tmp_out_path):
                    os.remove(tmp_out_path)
            except:
                pass

        return save_path

    def _create_mp3(self, audio, FileSizeLimit):
        """Create MP3 from audio input."""
        timestamp = str(int(time.time()))
        rand = os.urandom(8).hex()
        filename = f"{timestamp}_{rand}.mp3"
        output_root = os.path.join(os.getcwd(), "ComfyUI", "output")
        os.makedirs(output_root, exist_ok=True)
        save_path = os.path.join(output_root, filename)
        audio_path = self._get_audio_path(audio)

        if audio_path and os.path.exists(audio_path):
            self._convert_to_mp3(audio_path, save_path, FileSizeLimit)
        else:
            print("[PostToDiscord] No valid audio path found, creating placeholder")
            self._create_silent_mp3(save_path)

        print(f"[PostToDiscord] Saved MP3: {filename}")
        return save_path

    def _create_silent_mp3(self, save_path):
        """Create a minimal silent MP3 file."""
        try:
            cmd = [
                "ffmpeg",
                "-y",
                "-f", "lavfi",
                "-i", "anullsrc=r=44100:cl=mono",
                "-t", "1",
                "-q:a", "7",
                "-acodec", "libmp3lame",
                save_path
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        except Exception as e:
            print(f"[PostToDiscord] Warning: Failed to create silent MP3: {e}")
            # Create empty file as last resort
            with open(save_path, 'wb') as f:
                f.write(b'')

    def _convert_to_mp3(self, input_path, output_path, FileSizeLimit):
        """Convert audio to MP3 with file size limiting."""
        max_size_bytes = FileSizeLimit * 1024 * 1024
        bitrates = [192, 128, 96, 64, 48]  # kbps

        for bitrate in bitrates:
            cmd = [
                "ffmpeg",
                "-y",
                "-i", input_path,
                "-ab", f"{bitrate}k",
                "-ar", "44100",
                "-ac", "2",
                output_path
            ]

            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=300)
                if os.path.getsize(output_path) <= max_size_bytes:
                    break
                else:
                    print(f"[PostToDiscord] MP3 file too large ({bitrate}k), trying lower bitrate...")
            except Exception as e:
                print(f"[PostToDiscord] Warning: Failed to encode MP3 at {bitrate}k: {e}")
                continue

    def _get_audio_path(self, audio):
        """Extract file path from Audio object - with fallback to tensor extraction."""
        if audio is None:
            return None

        audio_path = self._get_audio_file_path(audio)
        if audio_path and os.path.exists(audio_path):
            return audio_path

        try:
            audio_tensor, sample_rate = self._get_audio_info_from_tensor(audio)
            if audio_tensor is not None:
                temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
                temp_wav_path = temp_wav.name
                temp_wav.close()

                self._save_audio_tensor_to_wav(audio_tensor, sample_rate, temp_wav_path)
                if os.path.exists(temp_wav_path):
                    print(f"[PostToDiscord] Created temp audio file: {temp_wav_path}")
                    return temp_wav_path
        except Exception as e:
            print(f"[PostToDiscord] Warning: Could not extract audio tensor: {e}")

        return None

    def _get_audio_file_path(self, audio):
        """Extract file path from Audio object."""
        if audio is None:
            return None

        if isinstance(audio, dict):
            if "audio_file" in audio:
                return audio["audio_file"]
            if "filename" in audio:
                filename = audio["filename"]
                subfolder = audio.get("subfolder", "")
                output_root = os.path.join(os.getcwd(), "ComfyUI", "output")
                if subfolder:
                    return os.path.join(output_root, subfolder, filename)
                return os.path.join(output_root, filename)

        if hasattr(audio, 'path'):
            return audio.path
        if hasattr(audio, 'file_path'):
            return audio.file_path
        if hasattr(audio, 'filename'):
            filename = audio.filename
            output_root = os.path.join(os.getcwd(), "ComfyUI", "output")
            for root, dirs, files in os.walk(output_root):
                if filename in files:
                    return os.path.join(root, filename)

        return None

    def _get_audio_info_from_tensor(self, audio):
        """Get audio tensor and sample rate from ComfyUI AUDIO format."""
        if audio is None:
            return None, 44100

        sample_rate = 44100  # Default
        if isinstance(audio, dict):
            if 'sample_rate' in audio:
                sample_rate = audio['sample_rate']
            if 'sr' in audio:
                sample_rate = audio['sr']
        if hasattr(audio, 'sample_rate'):
            sample_rate = getattr(audio, 'sample_rate')

        audio_tensor = self._extract_audio_tensor(audio)
        return audio_tensor, sample_rate

    def _extract_audio_tensor(self, audio, depth=0):
        """Extract audio tensor data from various input formats."""
        if audio is None:
            return None

        if hasattr(audio, 'detach'):
            if hasattr(audio, 'cpu'):
                audio = audio.detach().cpu()
            if hasattr(audio, 'numpy'):
                return audio.numpy()
            else:
                return np.array(audio)

        if isinstance(audio, np.ndarray):
            return audio

        if isinstance(audio, dict):
            tensor_keys = ['waveform', 'audio', 'data', 'tensor', 'samples', 'signal']
            for key in tensor_keys:
                if key in audio:
                    result = self._extract_audio_tensor(audio[key], depth + 1)
                    if result is not None:
                        return result

            for key, val in audio.items():
                if isinstance(val, (dict, list, tuple)):
                    result = self._extract_audio_tensor(val, depth + 1)
                    if result is not None:
                        return result

        if isinstance(audio, (list, tuple)):
            for item in audio:
                if hasattr(item, 'detach') or isinstance(item, np.ndarray):
                    result = self._extract_audio_tensor(item, depth + 1)
                    return result
                if isinstance(item, dict):
                    result = self._extract_audio_tensor(item, depth + 1)
                    if result is not None:
                        return result

        if hasattr(audio, 'audio'):
            result = self._extract_audio_tensor(audio.audio, depth + 1)
            if result is not None:
                return result

        if hasattr(audio, 'data'):
            data = audio.data
            if hasattr(data, 'detach') or isinstance(data, np.ndarray):
                if hasattr(data, 'cpu'):
                    data = data.detach().cpu()
                if hasattr(data, 'numpy'):
                    return data.numpy()
                return np.array(data)
            if isinstance(data, dict):
                result = self._extract_audio_tensor(data, depth + 1)
                if result is not None:
                    return result

        attrs = ['waveform', 'samples', 'audio_data', 'signal', 'wave', 'audio_tensor']
        for attr in attrs:
            if hasattr(audio, attr):
                val = getattr(audio, attr)
                if hasattr(val, 'detach') or isinstance(val, np.ndarray):
                    if hasattr(val, 'cpu'):
                        val = val.detach().cpu()
                    if hasattr(val, 'numpy'):
                        return val.numpy()
                    return np.array(val)
                if isinstance(val, dict):
                    result = self._extract_audio_tensor(val, depth + 1)
                    if result is not None:
                        return result

        return None

    def _save_audio_tensor_to_wav(self, audio, sample_rate, output_path):
        """Convert audio tensor to WAV file with proper channel handling."""
        try:
            if hasattr(audio, 'detach'):
                audio_data = audio.detach().cpu().numpy()
            elif hasattr(audio, 'numpy'):
                audio_data = audio.numpy()
            elif isinstance(audio, np.ndarray):
                audio_data = audio
            else:
                audio_data = np.array(audio)

            print(f"[PostToDiscord] Audio tensor shape: {audio_data.shape}, dtype: {audio_data.dtype}")

            if audio_data.ndim == 0:
                return False

            audio_data = np.asarray(audio_data)
            if audio_data.ndim == 3 and audio_data.shape[0] == 1:
                audio_data = audio_data[0]

            if audio_data.ndim == 2:
                if audio_data.shape[0] >= 2:
                    audio_data = np.mean(audio_data[:2], axis=0)
                else:
                    audio_data = audio_data[0]

            elif audio_data.ndim == 1:
                pass
            else:
                raise ValueError(f"Unsupported audio tensor shape: {audio_data.shape}")

            channels = 1

            print(f"[PostToDiscord] Processed audio shape: {audio_data.shape}, channels: {channels}, sample_rate: {sample_rate}")

            if audio_data.dtype != np.float32 and audio_data.dtype != np.float64:
                if audio_data.dtype in [np.int16, np.int32]:
                    audio_data = audio_data.astype(np.float32) / 32767.0
                elif audio_data.dtype == np.uint8:
                    audio_data = audio_data.astype(np.float32) / 255.0
                else:
                    audio_data = audio_data.astype(np.float32)

            audio_data = np.clip(audio_data, -1.0, 1.0)
            audio_int16 = (audio_data * 32767).astype(np.int16)
            with wave.open(output_path, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_int16.tobytes())

            return True

        except Exception as e:
            print(f"[PostToDiscord] Failed to save audio to WAV: {e}")
            return False

    def _get_audio_duration(self, audio):
        """Get audio duration in seconds."""
        if audio is None:
            return 0

        try:
            if isinstance(audio, dict):
                if "duration" in audio:
                    return audio["duration"]

            audio_path = self._get_audio_path(audio)
            if audio_path and os.path.exists(audio_path):
                cmd = [
                    "ffprobe",
                    "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    audio_path
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
                if result.returncode == 0 and result.stdout.strip():
                    return float(result.stdout.strip())

            if hasattr(audio, 'duration'):
                return audio.duration

        except Exception as e:
            print(f"[PostToDiscord] Warning: Could not get audio duration: {e}")

        return 0

    def _create_mp4_with_limit(self, images, audio, FileSizeLimit, FPS):
        """Create MP4 video with file size limiting (with Discord compatibility fixes)."""
        timestamp = str(int(time.time()))
        rand = os.urandom(8).hex()
        filename = f"{timestamp}_{rand}.mp4"
        output_root = os.path.join(os.getcwd(), "ComfyUI", "output")
        os.makedirs(output_root, exist_ok=True)
        save_path = os.path.join(output_root, filename)
        if FPS and FPS > 0:
            fps = float(FPS)
        else:
            fps = 24.0

        crf = 23
        max_file_size = FileSizeLimit * 1024 * 1024
        if isinstance(images, torch.Tensor):
            if len(images.shape) == 4:
                num_frames = images.shape[0]
                first_frame = self._tensor_to_rgb(images[0])
                h, w, _ = first_frame.shape
            elif len(images.shape) == 3:
                num_frames = 1
                first_frame = self._tensor_to_rgb(images)
                h, w, _ = first_frame.shape
            else:
                num_frames = 1
                first_frame = self._tensor_to_rgb(images[0])
                h, w, _ = first_frame.shape
        else:
            num_frames = len(images) if hasattr(images, '__len__') else 1
            first_frame = self._tensor_to_rgb(images[0])
            h, w, _ = first_frame.shape

        print(f"[PostToDiscord] Video info: {num_frames} frames, resolution {w}x{h}")
        video_duration = num_frames / fps if fps > 0 else 0
        print(f"[PostToDiscord] Creating video: {num_frames} frames at {fps:.2f} FPS (duration: {video_duration:.2f}s)")
        audio_path = None
        audio_duration = 0
        if audio is not None:
            try:
                audio_path = self._get_audio_path(audio)
                if audio_path and os.path.exists(audio_path):
                    audio_duration = self._get_audio_duration_from_file(audio_path)
                    print(f"[PostToDiscord] Audio duration: {audio_duration:.2f}s")
                    if audio_duration > 0:
                        diff = abs(video_duration - audio_duration)
                        if diff > 0.1:
                            print(f"[PostToDiscord] Note: Video ({video_duration:.2f}s) vs audio ({audio_duration:.2f}s) - FFmpeg will use -shortest")
                        else:
                            print(f"[PostToDiscord] Video and audio durations match well!")
            except Exception as e:
                print(f"[PostToDiscord] Warning: Audio processing failed: {e}")
                audio_path = None

        self._encode_video(images, fps, crf, audio_path, save_path, w, h)
        if os.path.getsize(save_path) > max_file_size:
            save_path = self._ensure_file_size_limit(save_path, audio_path, crf, w, h, max_file_size)

        print(f"[PostToDiscord] Saved MP4: {filename}")
        return save_path

    def _get_audio_duration_from_file(self, audio_path):
        """Get audio duration in seconds from file."""
        if not audio_path or not os.path.exists(audio_path):
            return 0

        try:
            cmd = [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                audio_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and result.stdout.strip():
                return float(result.stdout.strip())
        except Exception as e:
            print(f"[PostToDiscord] Warning: Could not get audio duration: {e}")

        return 0

    def _tensor_to_rgb(self, frame_tensor):
        """Convert tensor to RGB numpy array."""
        frame = frame_tensor.numpy()
        if frame.ndim == 3 and frame.shape[0] in (1, 3):
            frame = np.transpose(frame, (1, 2, 0))
        if frame.ndim == 2:
            frame = np.stack([frame] * 3, axis=-1)
        if frame.ndim == 3 and frame.shape[2] == 1:
            frame = np.repeat(frame, 3, axis=2)
        frame = np.clip(frame, 0, 1)
        frame = (frame * 255).astype(np.uint8)
        return frame

    def _encode_video(self, images, fps, crf, audio_path, save_path, w, h):
        """Encode video using ffmpeg with Discord-compatible settings.

        Key fixes for Discord compatibility:
        - Uses yuv420p pixel format (required for Discord preview)
        - Adds -movflags +faststart for streaming playback
        - Uses libx264 codec (required for Discord)
        """
        def to_rgb(frame_tensor):
            return self._tensor_to_rgb(frame_tensor)

        temp_raw = tempfile.NamedTemporaryFile(suffix='.raw', delete=False)
        temp_raw_path = temp_raw.name
        temp_raw.close()

        try:
            with open(temp_raw_path, 'wb') as f:
                for img in images:
                    f.write(to_rgb(img).tobytes())

            cmd = [
                "ffmpeg",
                "-y",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}",
                "-framerate", str(fps),
                "-i", temp_raw_path,
            ]

            if audio_path and os.path.exists(audio_path):
                cmd.extend(["-i", audio_path])
                cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

            cmd.extend([
                "-r", str(fps),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", str(crf),
                "-movflags", "+faststart",
                save_path
            ])

            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stdout, stderr = proc.communicate(timeout=600)

            if proc.returncode != 0:
                stderr_text = stderr.decode('utf-8', errors='ignore') if stderr else ""
                raise RuntimeError(f"FFmpeg encoding failed: {stderr_text}")

        finally:
            try:
                os.remove(temp_raw_path)
            except:
                pass

    def _ensure_file_size_limit(self, save_path, audio_path, initial_crf, w, h, max_file_size):
        """Ensure file size is under the limit by re-encoding with higher CRF."""
        max_crf = 51
        current_crf = initial_crf
        while os.path.getsize(save_path) > max_file_size:
            if current_crf >= max_crf:
                break

            current_crf = min(current_crf + 2, max_crf)
            print(f"[PostToDiscord] File size exceeds {max_file_size / (1024*1024):.0f}MB ({os.path.getsize(save_path) / (1024*1024):.2f}MB). Re-encoding with CRF {current_crf}...")
            temp_path = save_path + ".tmp.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-i", save_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", str(current_crf),
                "-movflags", "+faststart",
                "-c:a", "copy",
                temp_path
            ]

            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                stdout, stderr = proc.communicate(timeout=300)

                if proc.returncode == 0:
                    try:
                        os.remove(save_path)
                        os.rename(temp_path, save_path)
                        print(f"[PostToDiscord] Re-encoded file size: {os.path.getsize(save_path) / (1024*1024):.2f}MB (CRF: {current_crf})")
                    except Exception as e:
                        print(f"[PostToDiscord] WARNING: Failed to replace file: {e}")
                        try:
                            os.remove(temp_path)
                        except:
                            pass
                        break
                else:
                    break

            except Exception as e:
                print(f"[PostToDiscord] WARNING: Re-encoding failed: {e}")
                try:
                    os.remove(temp_path)
                except:
                    pass
                break

        return save_path

    def _prepare_embed(self, prompt, negative, size_str, output_format, file_size, filename,
                      num_frames=0, audio_duration=0, audio_bitrate=0, audio_sample_rate=0,
                      has_audio=False, video_duration=0, video_fps=0, video_codec="", username=""):
        """Prepare comprehensive Discord embed with extensive file information.

        Args:
            prompt: Positive prompt
            negative: Negative prompt
            size_str: Image/video resolution string (e.g., "512x512")
            output_format: File format (png, mp3, mp4)
            file_size: File size in bytes
            filename: Name of the file
            num_frames: Number of frames (for image sequences)
            audio_duration: Audio duration in seconds
            audio_bitrate: Audio bitrate in bps
            audio_sample_rate: Audio sample rate in Hz
            has_audio: Whether file has audio track
            video_duration: Video duration in seconds
            video_fps: Video frames per second
            video_codec: Video codec name
            username: Username who posted
        """
        file_size_mb = file_size / (1024 * 1024)
        embed_color = 0x7289DA
        prompt_display = prompt[:1000] if prompt else "N/A"
        negative_display = negative[:500] if negative else "None"
        description = f"**Prompt:**\n{prompt_display}"
        if negative and negative.strip():
            description += f"\n\n**Negative:**\n{negative_display}"

        file_info = []
        file_info.append(f"**Size:** {size_str}")
        file_info.append(f"**Format:** {output_format.upper()}")
        file_info.append(f"**File Size:** {file_size_mb:.2f} MB")
        if output_format == "mp4":
            if video_duration > 0:
                file_info.append(f"**Duration:** {video_duration:.2f}s")
            if video_fps > 0:
                file_info.append(f"**FPS:** {video_fps:.1f}")
            if video_codec:
                file_info.append(f"**Codec:** {video_codec}")
            if num_frames > 0:
                file_info.append(f"**Frames:** {num_frames}")
            if has_audio:
                file_info.append(f"**Audio:** Yes")
        elif output_format == "mp3":
            if audio_duration > 0:
                file_info.append(f"**Duration:** {audio_duration:.2f}s")
            if audio_bitrate > 0:
                file_info.append(f"**Bitrate:** {audio_bitrate // 1000}kbps")
            if audio_sample_rate > 0:
                file_info.append(f"**Sample Rate:** {audio_sample_rate}Hz")
        elif output_format == "png" and num_frames > 0:
            file_info.append(f"**Frames:** {num_frames}")

        embed = {
            "title": f"ComfyUi Generation - {filename}",
            "color": embed_color,
            "description": description,
            "fields": [],
            "footer": {
                "text": "ComfyUi Generation"
            },
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        }

        if username:
            embed["author"] = {
                "name": f"Posted by: {username}",
                "icon_url": "https://avatars.githubusercontent.com/u/166579949?s=48&v=4"
            }

        for info in file_info:
            parts = info.replace("**", "").split(": ", 1)
            if len(parts) == 2:
                field_name = parts[0]
                field_value = parts[1]
                embed["fields"].append({
                    "name": field_name,
                    "value": field_value,
                    "inline": True
                })

        return embed

    def _post_to_webhook(self, webhook_url, username, embed_data, file_path, file_format):
        """Post message and file to Discord webhook."""
        if file_format == "png":
            content_type = "image/png"
        elif file_format == "mp4":
            content_type = "video/mp4"
        elif file_format == "mp3":
            content_type = "audio/mpeg"
        else:
            content_type = "application/octet-stream"

        with open(file_path, 'rb') as f:
            file_content = f.read()

        file_size_mb = len(file_content) / (1024 * 1024)
        if file_size_mb > self.DISCORD_MAX_FILE_SIZE_MB:
            print(f"[PostToDiscord] WARNING: File size ({file_size_mb:.2f}MB) exceeds Discord limit ({self.DISCORD_MAX_FILE_SIZE_MB}MB)")

        files = {'file': (os.path.basename(file_path), file_content, content_type)}
        payload = {
            'username': username,
            'embeds': [embed_data]
        }

        response = requests.post(
            webhook_url,
            data={'payload_json': json.dumps(payload)},
            files=files,
            timeout=60
        )

        if response.status_code not in [200, 204]:
            print(f"[PostToDiscord] Webhook error: {response.status_code}")
            print(f"[PostToDiscord] Response: {response.text}")
            raise Exception(f"Discord webhook failed with status {response.status_code}")

NODE_CLASS_MAPPINGS = {"PostToDiscordNode": PostToDiscordNode}
NODE_DISPLAY_NAME_MAPPINGS = {"PostToDiscordNode": "Post to Discord"}
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']