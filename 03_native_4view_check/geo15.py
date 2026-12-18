from base15 import *
import shapely as sh
from shapely.geometry import shape
from shapely.ops import transform
from shapely.affinity import translate
from pyproj import Transformer
tr=Transformer.from_crs(4326,32648,always_xy=True)
features={q['properties']['name']:translate(transform(tr.transform,shape(q['geometry'])),-E,-N) for q in read(B/'window_and_literature_context.geojson')['features']}
slide=features['reactivated_fig7']
exclude=sh.union_all([v for k,v in features.items() if k!='analysis_window'])
windows={'west':(-1000,0),'south':(0,-1000)}

