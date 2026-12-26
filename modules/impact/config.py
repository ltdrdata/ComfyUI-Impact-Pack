import configparser
import logging
import os

version_code = [9, 7, 1]
version = f"V{version_code[0]}.{version_code[1]}" + (f'.{version_code[2]}' if len(version_code) > 2 else '')

my_path = os.path.dirname(__file__)
pack_root = os.path.abspath(os.path.dirname(os.path.dirname(my_path)))
old_config_path = os.path.join(my_path, "impact-pack.ini")
config_path = os.path.join(pack_root, "impact-pack.ini")
latent_letter_path = os.path.join(pack_root, "latent.png")


def default_config():
    return {
        'sam_editor_cpu': False,
        'sam_editor_model': 'sam_vit_b_01ec64.pth',
        'custom_wildcards': os.path.join(pack_root, "custom_wildcards"),
        'disable_gpu_opencv': True,
        'gpu_gaussian_blur': False,
        'wildcard_cache_limit_mb': 50
    }


def write_config():
    config = configparser.ConfigParser()
    config['default'] = {
                            'sam_editor_cpu': str(get_config()['sam_editor_cpu']),
                            'sam_editor_model': get_config()['sam_editor_model'],
                            'custom_wildcards': get_config()['custom_wildcards'],
                            'disable_gpu_opencv': get_config()['disable_gpu_opencv'],
                            'gpu_gaussian_blur': str(get_config()['gpu_gaussian_blur']),
                            'wildcard_cache_limit_mb': str(get_config()['wildcard_cache_limit_mb']),
                        }
    with open(config_path, 'w', encoding='utf-8') as configfile:
        config.write(configfile)


def read_config():
    try:
        config = configparser.ConfigParser()
        try:
            # utf-8-sig also accepts a file saved as "UTF-8 with BOM" by Windows editors
            config.read(config_path, encoding='utf-8-sig')
        except UnicodeDecodeError:
            # an impact-pack.ini written before the encoding was fixed uses the locale encoding
            config = configparser.ConfigParser()
            config.read(config_path)
        default_conf = config['default']

        custom_wildcards_path = default_conf.get('custom_wildcards', '').strip('\'"')

        if not os.path.exists(custom_wildcards_path):
            logging.warning(f"[Impact Pack] custom_wildcards path not found: {custom_wildcards_path}. Using default path.")
            custom_wildcards_path = os.path.join(pack_root, "custom_wildcards")

        default_conf['custom_wildcards'] = custom_wildcards_path

        cache_limit_mb = 50
        if 'wildcard_cache_limit_mb' in default_conf:
            try:
                cache_limit_mb = float(default_conf['wildcard_cache_limit_mb'])
            except ValueError:
                logging.warning(f"[Impact Pack] Invalid wildcard_cache_limit_mb value: {default_conf['wildcard_cache_limit_mb']}. Using default: 50")
                cache_limit_mb = 50

        return {
                    'sam_editor_cpu': default_conf['sam_editor_cpu'].lower() == 'true' if 'sam_editor_cpu' in default_conf else False,
                    'sam_editor_model': default_conf['sam_editor_model'].lower() if 'sam_editor_model' in default_conf else 'sam_vit_b_01ec64.pth',
                    'custom_wildcards': default_conf['custom_wildcards'],
                    'disable_gpu_opencv': default_conf['disable_gpu_opencv'].lower() == 'true' if 'disable_gpu_opencv' in default_conf else True,
                    'gpu_gaussian_blur': default_conf.get('gpu_gaussian_blur', 'false').lower() == 'true',
                    'wildcard_cache_limit_mb': cache_limit_mb
               }

    except (FileNotFoundError, KeyError, configparser.Error, ValueError, UnicodeDecodeError, AttributeError):
        logging.exception("[Impact Pack] Failed to read impact-pack.ini — using hardcoded defaults")
        return default_config()


cached_config = None


def get_config():
    global cached_config

    if cached_config is None:
        if os.path.exists(config_path):
            cached_config = read_config()
        else:
            cached_config = default_config()
            try:
                write_config()
            except OSError as e:
                logging.warning(f"[Impact Pack] Failed to create impact-pack.ini — using hardcoded defaults: {e}")

    return cached_config
