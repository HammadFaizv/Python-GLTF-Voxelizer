import json

import numpy as np

from voxelizer.assign import BlockPalette, linear_to_lab
from voxelizer.color import delta_e_2000


def main():
    palette = BlockPalette('concrete', texture_weight=0, candidates=512)
    baseline = BlockPalette('concrete', metric='rgb')
    colors = np.random.default_rng(23).random((500, 3))
    lab = linear_to_lab(colors)
    result = {'seed': 23, 'samples': len(colors), 'palette': 'concrete', 'texture_weight': 0,
              'metric': 'Mean CIEDE2000 distance', 'input_space': 'linear RGB'}
    for name, matcher in [('rgb', baseline), ('ciede2000', palette)]:
        indices = matcher.match(colors)-1
        errors = [delta_e_2000(target, palette.face_lab[index, 0]) for target, index in zip(lab, indices)]
        result[name] = float(np.mean(errors))
    result['improvement_percent'] = 100*(result['rgb']-result['ciede2000'])/result['rgb']
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
