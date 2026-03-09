from matplotlib.colors import LinearSegmentedColormap

from src.utils.plotting import *


# definition of design libraries
ibm_design_library = {
    'aqua': '#31C9B0',
    'light_blue': '#648FFF',
    'purple': '#785EF0',
    'hot_pink': '#DC267F',
    'orange': '#FE6100',
    'yellow': '#FFB000',
}
ibm_design_library_colors = [
    'purple',
    'orange',
    'light_blue',
    'hot_pink',
    'yellow',
    'aqua'
]
tol = {
    'indigo': '#332288',
    'green': '#117733',
    'aqua': '#44AA99',
    'lightblue': '#88CCEE',
    'sand': '#DDCC77',
    'rose': '#CC6677',
    'orchid': '#AA4499',
    'violetred': '#882255'
}

basecolor = (1.0, 1.0, 1.0)
nodes = [0.0, 1.0]

# transitioning from full transparency to full color
aqua_cmap = LinearSegmentedColormap.from_list(
    'aqua_cmap',
    list(zip(nodes, (ibm_design_library['aqua'] + '00', ibm_design_library['aqua'])))
)
light_blue_cmap = LinearSegmentedColormap.from_list(
    'light_blue_cmap',
    list(zip(nodes, (ibm_design_library['light_blue'] + '00', ibm_design_library['light_blue'])))
)
purple_cmap = LinearSegmentedColormap.from_list(
    'purple_cmap',
    list(zip(nodes, (ibm_design_library['purple'] + '00', ibm_design_library['purple'])))
)
hot_pink_cmap = LinearSegmentedColormap.from_list(
    'hot_pink_cmap',
    list(zip(nodes, (ibm_design_library['hot_pink'] + '00', ibm_design_library['hot_pink'])))
)
orange_cmap = LinearSegmentedColormap.from_list(
    'orange_cmap',
    list(zip(nodes, (ibm_design_library['orange'] + '00', ibm_design_library['orange'])))
)
yellow_cmap = LinearSegmentedColormap.from_list(
    'yellow_cmap',
    list(zip(nodes, (ibm_design_library['yellow'] + '00', ibm_design_library['yellow'])))
)
sand_cmap = LinearSegmentedColormap.from_list(
    'sand_cmap',
    list(zip(nodes, (tol['sand'] + '00', tol['sand'])))
)
rose_cmap = LinearSegmentedColormap.from_list(
    'rose_cmap',
    list(zip(nodes, (tol['rose'] + '00', tol['rose'])))
)


markers = ['o', 's', 'v', 'P', 'h', 'X', '^', '<', '>']
linestyles = ['dashed', 'dashdot', 'dotted', 'solid']
ibm_colors = ['orange', 'purple', 'light_blue', 'hot_pink', 'aqua', 'yellow']
tol_colors = ['sand', 'lightblue', 'violetred', 'aqua', 'orchid', 'rose', 'green', 'indigo']
ibm_palettes = [orange_cmap, purple_cmap, light_blue_cmap, hot_pink_cmap, aqua_cmap, yellow_cmap]
