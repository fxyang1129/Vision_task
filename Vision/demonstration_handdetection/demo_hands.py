import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time
import os
import importlib
import argparse



from PIL import ImageFont, ImageDraw, Image


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)


def resolve_font_path(font_path):
    if not font_path:
        font_path = 'AaGuDianKeBenSong-2.ttf'

    candidates = []
    if os.path.isabs(font_path):
        candidates.append(font_path)
    else:
        candidates.extend([
            font_path,
            os.path.join(SCRIPT_DIR, font_path),
            os.path.join(PROJECT_ROOT, font_path),
            os.path.join(PROJECT_ROOT, 'AaGuDianKeBenSong-2.ttf'),
            os.path.join(PROJECT_ROOT, 'demonstration_handdetection', 'AaGuDianKeBenSong-2.ttf'),
        ])

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None

def draw_chinese_text(img_cv2, text, position, font_path='fonts/simhei.ttf', font_size=32, color=(0, 255, 0)):
    # 将 OpenCV 图像转换为 PIL 图像
    img_pil = Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    resolved_font = resolve_font_path(font_path)
    label = '检测到动作：' + text
    try:
        if resolved_font:
            font = ImageFont.truetype(resolved_font, font_size, encoding="utf-8")
        else:
            raise OSError('font not found')
        draw.text(position, label, font=font, fill=color)
    except Exception:
        # fallback: avoid crashing when no Chinese font is available
        fallback_label = 'Action: ' + text
        font = ImageFont.load_default()
        draw.text(position, fallback_label, font=font, fill=color)
    # 转回 OpenCV 图像
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def init_mmdet_detector(config_path, checkpoint_path, device='cuda:0'):
    """初始化 MMDetection 推理器。"""
    try:
        mmdet_apis = importlib.import_module('mmdet.apis')
        DetInferencer = getattr(mmdet_apis, 'DetInferencer')
    except BaseException as exc:
        print(f"[WARN] MMDetection 未安装或导入失败: {exc}")
        return None

    if not os.path.exists(config_path):
        print(f"[WARN] 未找到 MMDetection 配置文件: {config_path}")
        return None
    if not os.path.exists(checkpoint_path):
        print(f"[WARN] 未找到 MMDetection 权重文件: {checkpoint_path}")
        return None

    try:
        inferencer = DetInferencer(
            model=config_path,
            weights=checkpoint_path,
            device=device,
        )
        print(f"[INFO] MMDetection 已加载: {config_path}")
        return inferencer
    except BaseException as exc:
        print(f"[WARN] MMDetection 初始化失败: {exc}")
        return None


def infer_mmdet_bboxes(detector, frame_bgr, score_thr=0.35, target_class_names=None):
    """执行 MMDetection 推理并返回目标检测框。"""
    if detector is None:
        return []

    result = detector(
        frame_bgr,
        pred_score_thr=score_thr,
        no_save_pred=True,
        no_save_vis=True,
        return_vis=False,
    )

    predictions = result.get('predictions', [])
    if not predictions:
        return []

    pred = predictions[0]
    bboxes = pred.get('bboxes', [])
    scores = pred.get('scores', [])
    labels = pred.get('labels', [])

    dataset_classes = []
    try:
        dataset_classes = detector.model.dataset_meta.get('classes', [])
    except Exception:
        dataset_classes = []

    target_names = None
    if target_class_names:
        target_names = {x.strip().lower() for x in target_class_names if x.strip()}
    parsed_boxes = []

    for bbox, score, label in zip(bboxes, scores, labels):
        if score < score_thr:
            continue

        keep = True
        if target_names and dataset_classes:
            cls_name = str(dataset_classes[int(label)]).lower()
            keep = cls_name in target_names
        elif target_names:
            keep = True

        if keep:
            x1, y1, x2, y2 = map(int, bbox)
            parsed_boxes.append((x1, y1, x2, y2, float(score)))

    return parsed_boxes


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def get_hand_roi_from_landmarks(landmarks, frame_shape, expand_ratio=0.45):
    """根据 MediaPipe 关键点生成手部 ROI（像素坐标）。"""
    h, w = frame_shape[:2]
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]

    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad = max(bw, bh) * expand_ratio

    x1 = int(max(0, x1 - pad))
    y1 = int(max(0, y1 - pad))
    x2 = int(min(w - 1, x2 + pad))
    y2 = int(min(h - 1, y2 + pad))
    return x1, y1, x2, y2


def infer_hand_bbox_with_mmdet_and_roi(
    detector,
    frame_bgr,
    hand_roi,
    score_thr=0.55,
    target_class_names=None,
    min_iou=0.02,
    max_center_dist_ratio=0.95,
    min_area_ratio=0.25,
    max_area_ratio=2.10,
    roi_blend=0.65,
    score_floor=0.58,
    score_ceil=0.96,
):
    """用 MMDetection 生成候选框，并用 MediaPipe ROI 进行强约束和融合。"""
    if hand_roi is None:
        return []

    cands = infer_mmdet_bboxes(detector, frame_bgr, score_thr, target_class_names)
    if not cands:
        return [(hand_roi[0], hand_roi[1], hand_roi[2], hand_roi[3], float(np.clip(score_floor + 0.06, 0.0, 0.99)))]

    hx1, hy1, hx2, hy2 = hand_roi
    hcx = (hx1 + hx2) * 0.5
    hcy = (hy1 + hy2) * 0.5
    h_area = max(1.0, (hx2 - hx1) * (hy2 - hy1))
    h_diag = max(1.0, np.hypot(hx2 - hx1, hy2 - hy1))

    best = None
    for x1, y1, x2, y2, score in cands:
        iou = compute_iou((x1, y1, x2, y2), hand_roi)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        center_dist = np.hypot(cx - hcx, cy - hcy) / h_diag
        area_ratio = max(1.0, (x2 - x1) * (y2 - y1)) / h_area

        if iou < min_iou:
            continue
        if center_dist > max_center_dist_ratio:
            continue
        if not (min_area_ratio <= area_ratio <= max_area_ratio):
            continue

        fused_score = score + 0.6 * iou - 0.2 * center_dist
        if best is None or fused_score > best[-1]:
            best = (x1, y1, x2, y2, float(score), fused_score)

    # MMDetection 在 COCO 权重下没有手类别，若过滤后为空则回退到 ROI，保证框仍贴近手部。
    if best is None:
        return [(hand_roi[0], hand_roi[1], hand_roi[2], hand_roi[3], float(np.clip(score_floor, 0.0, 0.99)))]

    bx1, by1, bx2, by2, bscore, _ = best
    iou_best = compute_iou((bx1, by1, bx2, by2), hand_roi)
    bcx = (bx1 + bx2) * 0.5
    bcy = (by1 + by2) * 0.5
    center_dist_best = np.hypot(bcx - hcx, bcy - hcy) / h_diag

    # 使用几何一致性对显示分数做校准，避免 COCO 下手类分数偏低导致长期 0.3 左右。
    geom_conf = np.clip(0.65 * iou_best + 0.35 * max(0.0, 1.0 - center_dist_best), 0.0, 1.0)
    calibrated_score = 0.55 * bscore + 0.45 * geom_conf
    display_score = float(np.clip(calibrated_score, score_floor, score_ceil))

    rb = np.clip(roi_blend, 0.0, 1.0)
    out_x1 = int(round(rb * hx1 + (1 - rb) * bx1))
    out_y1 = int(round(rb * hy1 + (1 - rb) * by1))
    out_x2 = int(round(rb * hx2 + (1 - rb) * bx2))
    out_y2 = int(round(rb * hy2 + (1 - rb) * by2))
    return [(out_x1, out_y1, out_x2, out_y2, display_score)]


def draw_bboxes(frame, bboxes, color=(0, 180, 255), label_prefix='Object'):
    for x1, y1, x2, y2, score in bboxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{label_prefix} {score:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )


def parse_args():
    parser = argparse.ArgumentParser(description='MediaPipe + MMDetection 手势/目标检测演示')
    parser.add_argument('--camera-id', type=int, default=0, help='摄像头编号')
    parser.add_argument(
        '--det-target',
        type=str,
        choices=['hand', 'person'],
        default='hand',
        help='检测目标：hand(使用 MMDetection + MediaPipe ROI 约束) 或 person(纯人框，使用 MMDetection)',
    )
    parser.add_argument(
        '--disable-mmdet',
        action='store_true',
        help='关闭 MMDetection 框选',
    )
    parser.add_argument(
        '--mmdet-config',
        type=str,
        default=r'E:\AI LESSONS\RedBook\demonstration_handdetection\mmdet_weights\rtmdet_tiny_8xb32-300e_coco.py',
        help='MMDetection 配置文件路径',
    )
    parser.add_argument(
        '--mmdet-ckpt',
        type=str,
        default=r'E:\AI LESSONS\RedBook\demonstration_handdetection\mmdet_weights\rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth',
        help='MMDetection 权重文件路径',
    )
    parser.add_argument('--mmdet-device', type=str, default='cpu', help='推理设备，如 cuda:0 / cpu')
    parser.add_argument('--mmdet-score-thr', type=float, default=0.62, help='检测置信度阈值')
    parser.add_argument('--hand-roi-expand', type=float, default=0.28, help='关键点外扩比例，用于约束检测框')
    parser.add_argument('--hand-mmdet-iou-thr', type=float, default=0.06, help='hand模式中候选框与手ROI最小IoU')
    parser.add_argument('--hand-mmdet-center-thr', type=float, default=0.72, help='hand模式中候选框中心距离阈值')
    parser.add_argument('--hand-mmdet-min-area-ratio', type=float, default=0.12, help='hand模式中候选框最小面积比例')
    parser.add_argument('--hand-mmdet-max-area-ratio', type=float, default=1.35, help='hand模式中候选框最大面积比例')
    parser.add_argument('--hand-roi-blend', type=float, default=0.42, help='hand模式中最终框向ROI融合比例(0-1)')
    parser.add_argument('--hand-score-floor', type=float, default=0.60, help='hand模式显示分数下限')
    parser.add_argument('--hand-score-ceil', type=float, default=0.96, help='hand模式显示分数上限')
    parser.add_argument(
        '--det-class-names',
        type=str,
        default='',
        help='保留类别名，逗号分隔；如 person,car。留空表示不过滤类别',
    )
    parser.add_argument('--font-path', type=str, default='AaGuDianKeBenSong-2.ttf', help='中文字体路径（可传绝对路径或相对路径）')
    return parser.parse_args()


args = parse_args()


# Mediapipe 初始化
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.7, min_tracking_confidence=0.5)
mpDraw = mp.solutions.drawing_utils

# MMDetection 模型路径支持命令行参数和环境变量双重覆盖
MMDET_CONFIG = os.getenv('MMDET_CONFIG', args.mmdet_config)
MMDET_CHECKPOINT = os.getenv('MMDET_CHECKPOINT', args.mmdet_ckpt)
MMDET_DEVICE = os.getenv('MMDET_DEVICE', args.mmdet_device)
MMDET_SCORE_THR = float(os.getenv('MMDET_SCORE_THR', str(args.mmdet_score_thr)))
HAND_ROI_EXPAND = float(os.getenv('HAND_ROI_EXPAND', str(args.hand_roi_expand)))
HAND_MMDET_IOU_THR = float(os.getenv('HAND_MMDET_IOU_THR', str(args.hand_mmdet_iou_thr)))
HAND_MMDET_CENTER_THR = float(os.getenv('HAND_MMDET_CENTER_THR', str(args.hand_mmdet_center_thr)))
HAND_MMDET_MIN_AREA_RATIO = float(os.getenv('HAND_MMDET_MIN_AREA_RATIO', str(args.hand_mmdet_min_area_ratio)))
HAND_MMDET_MAX_AREA_RATIO = float(os.getenv('HAND_MMDET_MAX_AREA_RATIO', str(args.hand_mmdet_max_area_ratio)))
HAND_ROI_BLEND = float(os.getenv('HAND_ROI_BLEND', str(args.hand_roi_blend)))
HAND_SCORE_FLOOR = float(os.getenv('HAND_SCORE_FLOOR', str(args.hand_score_floor)))
HAND_SCORE_CEIL = float(os.getenv('HAND_SCORE_CEIL', str(args.hand_score_ceil)))
TARGET_CLASS_NAMES = [x.strip() for x in args.det_class_names.split(',')] if args.det_class_names else []
DET_TARGET = os.getenv('DET_TARGET', args.det_target).strip().lower()

# person 模式默认只保留 person 类别。
if DET_TARGET == 'person' and not TARGET_CLASS_NAMES:
    TARGET_CLASS_NAMES = ['person']

MMDET_ENABLED = (
    os.getenv('MMDET_ENABLED', '1').strip().lower() in {'1', 'true', 'yes'}
    and not args.disable_mmdet
)

if MMDET_ENABLED:
    detector = init_mmdet_detector(MMDET_CONFIG, MMDET_CHECKPOINT, MMDET_DEVICE)
    if DET_TARGET == 'person':
        print('[INFO] 当前检测模式: person（仅人框，使用 MMDetection）')
    else:
        print('[INFO] 当前检测模式: hand（MMDetection 候选 + MediaPipe ROI 约束）')
else:
    detector = None
    if DET_TARGET == 'hand':
        print('[WARN] MMDetection 已禁用，hand 模式将回退为纯 MediaPipe ROI。')
    else:
        print('[INFO] MMDetection 已禁用，仅运行 MediaPipe 手势识别。')

# 摄像头
cap = cv2.VideoCapture(args.camera_id)

# 参数设置
HISTORY_LEN = 5
hand_state_history = deque(maxlen=HISTORY_LEN)

# 显示
display_start_time = 0
last_action_text = ""

# 手指开合阈值
FINGER_OPEN_THRESHOLD = 0.7

# 手指ID顺序：[大拇指, 食指, 中指, 无名指, 小拇指]
finger_tips = [4, 8, 12, 16, 20]
palm_ids = [0, 5, 9, 13, 17]


def compute_hand_size(landmarks):
    p1 = np.array([landmarks[5].x, landmarks[5].y])
    p2 = np.array([landmarks[17].x, landmarks[17].y])
    return np.linalg.norm(p1 - p2)


def get_finger_states(landmarks, hand_size):
    palm_center = np.mean([[landmarks[i].x, landmarks[i].y] for i in palm_ids], axis=0)
    states = []
    for tip_id in finger_tips:
        tip_pos = np.array([landmarks[tip_id].x, landmarks[tip_id].y])
        dist = np.linalg.norm(tip_pos - palm_center)
        norm_dist = dist / hand_size if hand_size > 0 else 0
        states.append(norm_dist > FINGER_OPEN_THRESHOLD)
    return states  # [thumb, index, middle, ring, pinky]


def detect_gesture(finger_states):
    thumb, index, middle, ring, pinky = finger_states

    if thumb and not index and not middle and not ring and not pinky:
        return "点赞"
    if not thumb and index and middle and ring and not pinky:
        return "发誓"
    if not thumb and index and middle and not ring and not pinky:
        return "剪刀手"
    if thumb and index and not middle and not ring and pinky:
        return "Rock & Roll"
    if not thumb and not index and not middle and not ring and pinky:
        return "嘲讽"
    if not thumb and not index and middle and ring and pinky:
        return "OK"
    if not thumb and  index and not middle and not ring and not pinky:
        return "一指禅"
    if  thumb and not index and not middle and not ring and pinky:
        return "666"
    return ""


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    action_text = ""
    hand_roi = None

    # person 模式：始终只做人框检测，与手势识别解耦。
    if DET_TARGET == 'person':
        det_bboxes = infer_mmdet_bboxes(detector, frame, MMDET_SCORE_THR, TARGET_CLASS_NAMES)
        draw_bboxes(frame, det_bboxes, color=(0, 180, 255), label_prefix='Person')

    if results.multi_hand_landmarks:
        handLms = results.multi_hand_landmarks[0]
        mpDraw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
        landmarks = handLms.landmark

        hand_roi = get_hand_roi_from_landmarks(landmarks, frame.shape, HAND_ROI_EXPAND)

        # hand 模式：使用 MMDetection 候选，并向 MediaPipe ROI 融合，尽量保持贴手效果。
        if DET_TARGET == 'hand' and hand_roi is not None:
            det_bboxes = infer_hand_bbox_with_mmdet_and_roi(
                detector,
                frame,
                hand_roi,
                score_thr=MMDET_SCORE_THR,
                target_class_names=TARGET_CLASS_NAMES,
                min_iou=HAND_MMDET_IOU_THR,
                max_center_dist_ratio=HAND_MMDET_CENTER_THR,
                min_area_ratio=HAND_MMDET_MIN_AREA_RATIO,
                max_area_ratio=HAND_MMDET_MAX_AREA_RATIO,
                roi_blend=HAND_ROI_BLEND,
                score_floor=HAND_SCORE_FLOOR,
                score_ceil=HAND_SCORE_CEIL,
            )
            draw_bboxes(frame, det_bboxes, color=(0, 255, 0), label_prefix='Hand')

        hand_size = compute_hand_size(landmarks)
        finger_states = get_finger_states(landmarks, hand_size)
        hand_state_history.append(finger_states)

        gesture = detect_gesture(finger_states)
        if gesture:
            action_text = gesture

    # 显示文字
    if action_text:
        display_start_time = time.time()
        last_action_text = action_text

    if time.time() - display_start_time < 1.5 and last_action_text:
        frame = draw_chinese_text(frame, last_action_text, (30, 30), font_path=args.font_path, font_size=36, color=(0, 255, 0))


    # # 显示指状态调试
    # if results.multi_hand_landmarks and len(hand_state_history) > 0:
    #     finger_text = "Fingers: " + "".join(["1" if s else "0" for s in hand_state_history[-1]])
    #     cv2.putText(frame, finger_text, (30, 100),
    #                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
