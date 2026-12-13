import random
import unittest
from training.rebuild import audit, crop_plan
from evaluation.score import score


def record(path, box):
    return dict(visible=path, query='blue cup', bbox=box)


class Reconstruction(unittest.TestCase):
    def test_geometry(self):
        rng = random.Random(3407)
        for box in ([0,0,.02,.03], [.9,.95,1,1], [.2,.3,.6,.8], [0,0,1,1]):
            for _ in range(100):
                (l,t,r,b), local = crop_plan(box, 335, 259, rng)
                self.assertTrue(0 <= l < r <= 335 and 0 <= t < b <= 259)
                for i,v in enumerate(local):
                    origin, length, total = (t,b-t,259) if i%2 else (l,r-l,335)
                    self.assertAlmostEqual((origin+v*length)/total,box[i])

    def test_overlap(self):
        row = record('a.png',[0,0,1,1])
        with self.assertRaises(ValueError):
            audit({'1':row},{'2':row})

    def test_iou_boundary(self):
        result = score({'1':record('a',[0,0,1,1])},{'1':record('a',[0,0,.5,1])})
        self.assertEqual(result,{'count':1,'mIoU':.5,'Acc@0.5':1.,'Acc@0.75':0.})

    def test_missing_predictions(self):
        with self.assertRaises(ValueError):
            score({'1':record('a',[0,0,1,1])}, {})
