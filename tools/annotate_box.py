#!/usr/bin/env python3
"""在标注图上拖一个框, 存成示例图提示用的标注文件 (笔记本上用, 需要显示器).

用法:
  python3 tools/annotate_box.py --image <图片> [--flip180] [--output <json>]

--flip180: 相机上下颠倒安装时用, 先把图转 180° 再标. 转正后的图存成 <图片名>_upright.jpg,
  JSON 里的框是转正后坐标, exemplar 直接用这张转正图 (流水线拼接时目标图也是转正的).

鼠标拖出矩形后按回车 / 空格确认, Esc 取消. 输出 JSON 与 sam3/test/draw_box.py 同格式:
  {"image": "<图片路径>", "box_xywh": [x, y, w, h], "box_xyxy": [x1, y1, x2, y2]}
另外存一张 <图片名>_box.jpg, 把框画在图上, 用来确认框对了没有.

把这个 JSON 和图片一起放进任务目录 (tasks/<task>/), task.yaml 里写:
  exemplar:
    image: <图片文件名>
    annotation: <json 文件名>
然后 python3 tools/deploy.py push 同步到机器人.
"""
import argparse
import json
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="标注图")
    ap.add_argument("--flip180", action="store_true",
                    help="标注前把图转 180° (相机上下颠倒安装), 保存转正图和它的框")
    ap.add_argument("--output", default=None, help="输出 JSON, 默认与图片同名 <图片名>_box.json")
    args = ap.parse_args()

    image = Path(args.image)
    img = cv2.imread(str(image))
    if img is None:
        raise SystemExit(f"图片读不出来: {image}")
    if args.flip180:
        img = cv2.flip(img, -1)
        image = image.with_name(f"{image.stem}_upright{image.suffix}")
        cv2.imwrite(str(image), img)
        print(f"已把图转 180° 存为 {image.name}")
    output = Path(args.output) if args.output else image.with_name(f"{image.stem}_box.json")

    window = f"draw box: {image.name} (drag a rectangle, ENTER/SPACE confirm, Esc cancel)"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    x, y, w, h = cv2.selectROI(window, img, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise SystemExit("没有画出框, 未保存")

    data = {"image": image.name, "box_xywh": [int(x), int(y), int(w), int(h)],
            "box_xyxy": [int(x), int(y), int(x + w), int(y + h)]}
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    preview = img.copy()
    x1, y1, x2, y2 = data["box_xyxy"]
    cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
    preview_path = image.with_name(f"{image.stem}_box.jpg")
    cv2.imwrite(str(preview_path), preview)

    print(f"已保存 {output}")
    print(f"  box_xywh = {data['box_xywh']}   box_xyxy = {data['box_xyxy']}")
    print(f"  预览图 (框已画出): {preview_path}")
    print("\ntask.yaml 里这样用:")
    print(f"  exemplar:\n    image: {image.name}\n    annotation: {output.name}")


if __name__ == "__main__":
    main()
