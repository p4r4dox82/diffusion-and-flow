export default function MethodPanel({ method }) {
  return (
    <article className={`panel ${method.id}`}>
      <p className="tag">{method.tag}</p>
      <h3>{method.title}</h3>
      <p>{method.description}</p>
      <div className="placeholder">
        <span>{method.trajectoryLabel}</span>
        <small>시간–위치 시각화 예정</small>
      </div>
      <p className="caption">{method.caption}</p>
    </article>
  );
}
