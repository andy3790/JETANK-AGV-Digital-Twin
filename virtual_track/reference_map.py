"""Square SSAFY mat traced from the user's photograph; dimensions are estimates.

Coordinates were picked on a 1000x750 version of 20261113_133233.jpg.
Homography is only a plane rectification, not a reconstruction of folds or camera calibration.
"""
import math
import json
from pathlib import Path

PHOTO_CORNERS = [[303,124],[735,164],[654,693],[30,505]]

# Cubic Bezier paths in reference-photo coordinates, outer loop clockwise in the photo.
SEGMENTS = [
    [[385,177],[440,182],[525,191],[577,197]],
    [[577,197],[617,198],[645,220],[641,252]],
    [[641,252],[630,300],[603,414],[591,453]],
    [[591,453],[579,492],[539,531],[481,522]],
    [[481,522],[415,505],[301,480],[242,466]],
    [[242,466],[199,458],[181,435],[195,394]],
    [[195,394],[211,342],[260,289],[281,252]],
    [[281,252],[299,221],[290,202],[337,184]],
    [[337,184],[354,178],[369,176],[385,177]],
]
BRANCHES = [
    [[[281,252],[313,294],[270,309],[226,339]]],
    [[[630,228],[551,266],[568,318],[613,349]],
     [[613,349],[699,409],[620,485],[542,509]]],
]
MARKERS = [
    ('orange',[[462,162],[529,169],[509,219],[439,211]],[.68,.29,.065]),
    ('green',[[283,198],[345,206],[319,257],[249,247]],[.05,.40,.24]),
    ('purple',[[199,325],[267,337],[226,404],[156,390]],[.16,.045,.30]),
    ('blue',[[231,419],[309,437],[267,520],[184,499]],[.045,.16,.57]),
    ('red',[[422,462],[513,483],[482,579],[385,553]],[.68,.10,.075]),
    ('yellow',[[584,308],[671,322],[650,389],[562,377]],[.68,.64,.035]),
]


def solve_linear(a,b):
    # Tiny pivoted Gaussian elimination keeps sampling usable without numpy.
    aug=[list(row)+[v] for row,v in zip(a,b)]
    for col in range(len(b)):
        pivot=max(range(col,len(b)),key=lambda i:abs(aug[i][col]))
        aug[col],aug[pivot]=aug[pivot],aug[col]
        divisor=aug[col][col]
        if abs(divisor)<1e-12: raise ValueError('Degenerate map corners')
        aug[col]=[x/divisor for x in aug[col]]
        for row in range(len(b)):
            if row!=col:
                factor=aug[row][col]
                aug[row]=[x-factor*y for x,y in zip(aug[row],aug[col])]
    return [row[-1] for row in aug]


def homography(src, dst):
    a,b=[],[]
    for (x,y),(u,v) in zip(src,dst):
        a.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
        b.extend([u,v])
    return solve_linear(a,b)+[1.0]


H_PHOTO_TO_UV = homography(PHOTO_CORNERS,[[0,0],[1,0],[1,1],[0,1]])


def transform(point, h=H_PHOTO_TO_UV):
    x,y=point; d=h[6]*x+h[7]*y+h[8]
    return [(h[0]*x+h[1]*y+h[2])/d,(h[3]*x+h[4]*y+h[5])/d]


def world(point,side):
    u,v=transform(point)
    return [(u-.5)*side,(.5-v)*side]


def sample_beziers(segments,side,steps=24):
    points=[]
    for seg in segments:
        for i in range(steps):
            t=i/steps; s=1-t
            points.append(world([s**3*seg[0][j]+3*s*s*t*seg[1][j]+3*s*t*t*seg[2][j]+t**3*seg[3][j] for j in (0,1)],side))
    points.append(world(segments[-1][-1],side))
    return points


def map_layout(side,path_file=None):
    # Reverse to CCW in world coordinates so positive lateral error means inside/left.
    outer=list(reversed(sample_beziers(SEGMENTS,side)[:-1]))
    branches=[sample_beziers(b,side) for b in BRANCHES]
    if path_file:
        data=json.loads((Path(__file__).resolve().parent/path_file).read_text(encoding='utf-8'))
        outer=[[x*side,y*side] for x,y in data['outer_points']]
        branches=[[[x*side,y*side] for x,y in b] for b in data['branches']]
    markers=[{'name':n,'corners':[world(p,side) for p in pts],'color':c} for n,pts,c in MARKERS]
    routes={'outer':outer}
    # Branch routes substitute the matching part of the outer loop, without jumps.
    for name,branch in zip(('left_branch','right_branch'),branches):
        start=min(range(len(outer)),key=lambda i:math.dist(outer[i],branch[0]))
        end=min(range(len(outer)),key=lambda i:math.dist(outer[i],branch[-1]))
        # Both photo traces were picked top-to-bottom, but opposite sides have
        # opposite travel directions. Replace the SHORT outer arc, not a whole lap.
        if (end-start)%len(outer)>len(outer)/2:
            branch=list(reversed(branch)); start,end=end,start
        remainder=[]; i=end
        while i!=start:
            remainder.append(outer[i]); i=(i+1)%len(outer)
        joined=branch+remainder
        route=[]
        for p in joined:
            if not route or math.dist(p,route[-1])>1e-9:
                route.append(p)
        if math.dist(route[0],route[-1])<1e-9:
            route.pop()
        routes[name]=route
    return {'map_side_m':side,'outer_points':outer,'branches':branches,'routes':routes,'markers':markers,
            'photo_corners_1000x750':PHOTO_CORNERS,'homography_photo_to_uv':H_PHOTO_TO_UV}
