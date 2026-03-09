import os

import seaborn as sns
import matplotlib.pyplot as plt

from matplotlib import font_manager

from src.utils import root_path

# set seaborn style
sns.set_style('whitegrid')

publish = int(os.getenv('PUBLISH')) if os.getenv('PUBLISH') is not None else False

# set font
if publish:
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['text.usetex'] = True
    plt.rcParams['mathtext.fontset'] = 'stix'
else:
    font_dirs = [os.path.join(root_path, 'data/fonts/inter/')]
    font_files = font_manager.findSystemFonts(fontpaths=font_dirs)
    for font_file in font_files:
        font_manager.fontManager.addfont(font_file)
    plt.rcParams['font.family'] = 'Inter'
