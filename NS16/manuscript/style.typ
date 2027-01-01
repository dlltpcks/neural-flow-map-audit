#let navy = rgb("#112E43")
#let ink = rgb("#192C39")
#let muted = rgb("#435C6C")
#let teal = rgb("#006F64")
#let rule = rgb("#AFBFCA")
#let tint = rgb("#EDF4F6")
#let sans = "DejaVu Sans"
#let refs = json("references.json")
#let d = json("numbers/values.json")
#let checks = json("numbers/audit.json")
#let title = "Dissipation errors in neural flow maps at matched accuracy"
#let author = "Sechan Lee"
#let affiliation = "Independent Researcher"
#let orcid = "0009-0007-1048-0035"
#let identity = block(width:100%,above:0pt,below:13pt)[
  #set text(font:sans,size:9pt,fill:muted,hyphenate:false)
  #set par(justify:false,leading:.55em)
  #grid(columns:(1fr,auto),align:(left+horizon,right+horizon),
    [#text(size:11.9pt,fill:navy,weight:"bold",author) #h(5pt) #affiliation],
    link("https://orcid.org/" + orcid,[ORCID #h(2pt) #orcid]))
  #v(9pt)
  #block(fill:tint,width:100%,inset:(x:7pt,y:7pt))[
    #set text(size:8.45pt)
    #grid(columns:(1fr,auto),align:(left+horizon,right+horizon),
      [#text(fill:navy,weight:"bold")[Research report] #h(3pt) · #h(3pt) No peer review],
      [#link(<sec35>)[#text(fill:teal,weight:"bold")[Extensive AI use] #h(2pt) · #h(2pt) Project roles and checks, §35]])
  ]
]
#let layout(body) = {
  set document(title:title, author:author,
    description:"Research report with extensive AI involvement. A matched comparison of one-step neural predictors of truncated two-dimensional Navier–Stokes flow, with weight-derived reconstructions and finite interventions.",
    keywords:("Navier–Stokes", "neural flow maps", "energy dissipation", "enstrophy", "mechanistic interpretability", "Taylor expansion", "reproducibility", "research report", "extensive AI use", orcid))
  set page(paper: "a4", margin: (left: 22.8mm,right:22.8mm,top:23mm,bottom:22.7mm),
    header-ascent: 6mm, footer-descent: 6.5mm,
    header: context {
      set text(font:sans,size:8pt,fill:muted)
      grid(columns:(1fr,auto),link(<sec01>,text(weight:"bold",tracking:.55pt,fill:teal)[NEURAL FLOW MAPS]), [#author #h(5pt) / #h(5pt) Research report])
      v(4pt)
      line(length:100%,stroke:.55pt+rule)
    },
    footer: context {
      line(length:100%,stroke:.45pt+rule)
      v(4pt)
      set text(font:sans, size:7.8pt,fill:muted)
      grid(columns:(1fr,auto),[v1.0.0 #h(2pt) · #h(2pt) 1 January 2027 #h(8pt) #link(<sec35>)[Code, AI use and verification]], [#text(fill:navy,weight:"bold")[#counter(page).display("1")] #h(1.2pt) / #h(1.2pt) #counter(page).final().first()])
    })
  set text(font:"Libertinus Serif",size:11.1pt,fill:ink,lang:"en",hyphenate:true)
  set par(justify:true,leading:.565em,spacing:.81em,first-line-indent:0pt)
  set math.equation(numbering:none)
  show math.equation.where(block:true): set block(above: .74em,below:.74em)
  show heading.where(level:1): it => {
    set text(font:sans,weight:"bold",size:17.5pt,fill:navy,hyphenate:false)
    set par(justify:false,leading:.58em)
    block(above:0pt,below:11pt,it.body)
  }
  show heading.where(level:2): it => {
    set text(font:sans,weight:"bold",size:11.25pt,fill:navy,hyphenate:false)
    block(above:12pt,below:5.6pt,it.body)
  }
  show raw: set text(font:"DejaVu Sans Mono",size:.83em)
  show strong: set text(weight:"bold",fill:navy)
  show link: set text(fill:teal)
  body
}
#let kicker(s) = block(above:0pt,below:8.6pt,text(font:sans,weight:"bold",size:8.2pt,tracking:.8pt,fill:teal,upper(s)))
#let section(num,s,head)={
  pagebreak(weak:true)
  kicker(if num=="" { s } else { num+"   /   "+s })
  if num=="" {heading(level:1,head)} else { [#heading(level:1,head)#label("sec"+num)] }
}
#let guide(items) = block(width:100%,above:15pt,below:0pt,stroke:(top:.58pt+rule),inset:(top:12pt))[
  #set text(size:8.8pt,font:sans,fill:ink,hyphenate:false)
  #set par(justify:false)
  #grid(columns:(1fr,1fr,1fr),row-gutter:8pt,column-gutter:6pt,
    ..items.map(t=>link(label("sec"+t.first()),[#text(weight:"bold",t.first())#h(5pt)#t.last()])))
]
#let sub(head)=heading(level:2,head)
#let openhead(head,first:false) = block(above:if first {12pt} else {14pt},below:7pt)[
  #show heading.where(level:1): it => text(font:sans,weight:"bold",size:11.25pt,fill:navy,hyphenate:false,it.body)
  #heading(level:1,head)
]
#let cite(..ks) = {
  let links=ks.pos().map(k=>link(refs.at(k).url, str(refs.at(k).number)))
  text(font:sans,size:.79em,fill:teal)[\[#links.join([, ])\]]
}
#let note(txt)=block(width:100%,above:6.5pt,below:8pt)[
  #set text(font:sans,size:8.55pt,fill:muted)
  #set par(justify:false,leading:.52em,spacing:.54em)
  #txt
]
#let lead(txt)=block(width:100%,above:11pt,below:9.5pt,inset:(left:10pt,right:8pt,top:5.6pt,bottom:6.3pt),stroke:(left:1.65pt+teal))[
  #set text(fill:navy,size:11.2pt)
  #set par(justify:false,leading:.52em)
  #txt
]
#let caption(id,txt)=block(width:100%,above:6pt,below:8pt)[
  #set text(font:sans,size:8.65pt,fill:muted)
  #set par(justify:false,leading:.49em)
  #text(weight:"bold",fill:teal)[#id#h(6pt)]#txt
]
#let plain-name = (
  example:"A vorticity and velocity field with opposing error signs. J alone gains energy. A alone gains enstrophy.",
  scale:"A frozen random network is easier to reproduce than the high-accuracy alternating model but makes a markedly worse prediction.",
  matched:"Prediction errors differ by less than one percent within each pair. Energy gain counts are consistently higher in J.",
  dose:"At unit gain A has fewer energy increases. At zero gain A has the most. Enstrophy is shown on the same scale.",
  errors:"Approximation error decreases sharply with degree. A has a larger local cubic contribution than J.",
  triad:"Two wave interactions with similar magnitudes and opposite signs cancel. Selective suppression reveals the other interaction.",
  edits:"Four target words in three trained models per family. Hits vary with the choice of sites and the protected output space.",
  interaction:"All three fits show an excess increase in energy and enstrophy mistakes in A relative to J after removal. Intervals vary across inputs within each pair.",
  crossings:"Histogram of the smallest number of layer removals producing a gain among cases with a new gain after removal in every layer. Rows use their own totals.",
  orders:"Paired gain-count ratios after deleting a local cubic, higher odd terms or both. A ratio below one means fewer errors in A.",
  endpoint:"Horizontal velocity update and errors on a fixed field. Two error columns use the same color scale. The residual has its own scale.",
  severity:"Counts of energy and enstrophy gains as the reporting threshold rises. All thresholds use the same fields.",
  strength:"Ordering wave pairs by the strength of their learned mixed response exposes a weak tail. Suppression lowers one-step error.")
#let fig(name,id,txt,hgt:100%) = block(width:100%,above:10.5pt,below:10pt,breakable:false)[
  #align(center,image("art/"+name+".svg",width:hgt,alt:plain-name.at(name)))
  #caption("Figure "+str(id)+".",txt)
]
#let tab(heading,rows,cols:none,sz:8.7pt,pad:5pt,left:(0,),highlight:(),rowshade:true) = {
  let n=heading.len()
  let widths=if cols==none{(1fr,)+ (auto,)*(n - 1)}else{cols}
  let values=rows.enumerate().map(v=>{
    let (i,r)=v
    assert.eq(r.len(),n)
    r.map(x=>if highlight.contains(i){text(fill:teal,weight:"bold",x)}else{x})
  }).flatten()
  block(above:7.5pt,below:5pt,breakable:false,width:100%)[
    #set text(font:sans,size:sz,hyphenate:false,fill:ink)
    #set par(justify:false,leading:.45em)
    #table(columns:widths,align:(x,y)=>if left.contains(x){start+horizon}else{end+horizon},
       stroke:none,inset:(x:5.5pt,y:pad),
       fill:(x,y)=>if y==0{tint}else if rowshade and calc.even(y){rgb("#F6F9FA")}else{none},
       table.hline(stroke:.85pt+navy),
       table.header(..heading.map(v=>text(weight:"bold",size:sz - .28pt,fill:navy,v))),
       table.hline(stroke:.4pt+rule),..values,table.hline(stroke:.55pt+rule))
  ]
}
#let links(lo,hi) = {
  set par(leading:.50em,justify:false)
  for (k,rec) in refs.pairs() {
    if rec.number < lo or rec.number > hi { continue }
    let l=rec.authors.split(", ")
    let name=if l.len()>5 { l.slice(0,3).join(", ")+", et al." }else{rec.authors}
    block(above:5.35pt,below:5.35pt,breakable:false,width:100%)[
      #grid(columns:(23pt,1fr),column-gutter:3pt,
        text(font:sans,size:8.3pt,weight:"bold",fill:teal)[#str(rec.number)],
        [
          #set text(size:10.3pt)
          #name (#rec.year). #emph(rec.title)#if not rec.title.ends-with("?") and not rec.title.ends-with(".") [.]
          #text(font:sans,size:8.2pt,link(rec.url,rec.venue))
        ])
    ]
  }
}
