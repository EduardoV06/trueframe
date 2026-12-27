## A natureza assimétrica do sinal EXIF
O ponto mais importante antes de qualquer implementação: o EXIF prova inocência, não culpa.
EXIF completo e fisicamente consistente não significa que a imagem é real — qualquer biblioteca pode injetar campos válidos. Mas EXIF ausente, incompleto ou internamente contraditório é evidência genuína de síntese ou manipulação.
Isso cria uma assimetria fundamental no score: a penalização por inconsistência deve ser forte, mas a recompensa por consistência deve ser moderada. Uma imagem "perfeita demais" no EXIF — todos os campos canônicos presentes, todos os valores fisicamente plausíveis, GPS coerente com horário — é levemente suspeita por si só, porque câmeras reais no mundo real têm imperfeições e histórico de processamento.

## As três camadas de análise
### Camada 1 — Presença e completude
O primeiro nível é o mais simples: quais campos existem e o que sua presença ou ausência implica.
Câmeras reais produzem dois perfis distintos. Uma câmera `DSLR` como a Canon 6D vai gerar: `Make`, `Model`, `DateTime`, `DateTimeOriginal`, `DateTimeDigitized`, `ExposureTime`, `FNumber`, `ISOSpeedRatings`, `FocalLength`, `FocalLengthIn35mmFilm`, `ExposureProgram`, `MeteringMode`, `Flash`, `WhiteBalance`, `LensModel`, e frequentemente `GPSInfo`. Um smartphone vai gerar campos similares mais `GPSInfo` quase sempre presente e campos específicos do fabricante em IFD privados.
Imagens de IA geradas diretamente pelos modelos não têm nenhum desses campos — saem sem EXIF ou com EXIF mínimo injetado pelo software de exportação (Software: GIMP, Software: Photoshop, às vezes a string do próprio gerador).
O sinal não é ausência total — redes sociais removem EXIF ativamente (Instagram, WhatsApp, Twitter). O sinal é ausência seletiva: campos que uma câmera sempre gera juntos aparecem separados, ou campos de alto nível existem sem os campos de baixo nível que os acompanham. Por exemplo:

FocalLength sem Make e Model — focal length de qual câmera?
DateTime sem DateTimeOriginal — a data de criação existe mas a data de captura não?
GPSInfo sem nenhum campo de câmera — GPS foi injetado num arquivo sem origem de câmera

Essa presença seletiva é o fingerprint de injeção manual de metadados.
### Camada 2 — Consistência física interna
Esta é a camada mais forte e o coração do módulo. Os campos EXIF obedecem a relações físicas determinísticas que são muito difíceis de forjar de forma coerente.
A equação de exposição é o exemplo mais robusto. Em fotografia, a exposição correta é determinada por: EV = log₂(N²/t), onde N é o f-number e t é o tempo de exposição em segundos. Para uma cena com luminância L e ISO S, a equação completa é EV = log₂(L·S/12.5). Isso significa que ExposureTime, FNumber e ISOSpeedRatings devem ser mutuamente consistentes dentro de uma margem razoável. Uma foto com ExposureTime = 1/8000s, FNumber = f/1.4 e ISO = 12800 é fisicamente impossível em qualquer condição de iluminação — ou está em pleno sol absurdo ou os valores foram inventados.
A relação focal length / crop factor é outro teste forte. FocalLength é a distância focal real da lente em milímetros. FocalLengthIn35mmFilm é o equivalente em full-frame. A razão entre os dois é o crop factor do sensor, que é um número fixo para cada câmera: Canon APS-C tem 1.6x, Nikon APS-C tem 1.5x, Micro 4/3 tem 2.0x, full-frame tem 1.0x. Se Make: Nikon e Model: D3500 (APS-C, crop 1.5x), então FocalLengthIn35mmFilm / FocalLength deve ser 1.5 ± uma margem pequena. Se a razão não bate com o modelo declarado, alguém alterou os campos independentemente.
A cadeia temporal tem três timestamps que devem seguir uma ordem estrita: DateTimeOriginal (momento do disparo) ≤ DateTimeDigitized (quando foi processado/digitalizado) ≤ DateTime (última modificação). Para uma câmera digital moderna, os três geralmente são idênticos ao momento do disparo. Para uma foto escaneada, DateTimeOriginal pode ser anterior. O que nunca pode acontecer: DateTimeOriginal posterior a DateTime, ou DateTimeDigitized anterior a DateTimeOriginal.
GPS e timestamp devem ser coerentes em fuso horário. GPSTimeStamp é armazenado em UTC. DateTime é armazenado no fuso horário local da câmera (sem offset explícito na maioria das câmeras). A diferença entre os dois deve corresponder a um fuso horário válido (offset múltiplo de 30 minutos, entre -12h e +14h). Se a diferença é 7 horas e 23 minutos, alguém editou um dos campos separadamente.
Flash e condições de exposição têm uma relação física: Flash = fired com ExposureTime = 1/8000s é impossível na maioria das câmeras — o flash sync speed máximo é tipicamente 1/250s para flash convencional (HSS é uma exceção que aparece em campos específicos). Flash = did not fire com ISO = 102400 num ambiente onde o EXIF indica luz de dia via LightSource é uma contradição diferente.
O LensModel quando presente deve ser fisicamente compatível com FocalLength. Uma lente 70-200mm f/2.8 não pode ter FocalLength = 24mm — está fora do range da lente declarada.
### Camada 3 — Cadeia de software e proveniência
O campo Software e ProcessingSoftware contam a história de quem tocou na imagem. Câmeras DSLR saem com Software: <firmware da câmera>, por exemplo Adobe Photoshop Lightroom 6.0 (Windows) se foi processado, ou simplesmente o modelo da câmera.
Os casos forenses aqui são em gradações:
O mais conclusivo: Software contém strings de geradores conhecidos. Stable Diffusion às vezes embute stable-diffusion no campo. Midjourney tem metadados no PNG chunk parameters que não é EXIF mas é parseável. DALL-E e Firefly às vezes deixam strings identificáveis.
Mais sutil: a cadeia de software é impossível para o hardware declarado. Make: Canon com Software: Hasselblad Phocus — fabricantes diferentes, sem razão para essa combinação. Ou Make: Leica com metadados que incluem campos de namespace Sony.
Ainda mais sutil: a versão do software é incompatível com a data. DateTime: 2018:03:15 com Software: Adobe Lightroom Classic 12.0 — o Lightroom 12 foi lançado em 2022. A imagem foi gerada em 2018 mas processada com software que não existia?
O campo HostComputer quando presente revela o sistema operacional. Inconsistências entre HostComputer e o software declarado são sinais fracos mas acumuláveis.

Como o score de desconfiança se acumula
A arquitetura do score deve ser aditiva com saturação, não multiplicativa. Cada inconsistência detectada adiciona uma quantidade ao score de desconfiança proporcional à sua força diagnóstica:
Inconsistências conclusivas (score próximo de 1.0 imediatamente):

String de gerador de IA identificada no campo Software
Relação focal/crop matematicamente impossível com o modelo declarado
DateTimeOriginal posterior a DateTime

Inconsistências fortes (adicionam 0.3–0.5):

Equação de exposição violada por margem grande
GPS timestamp incompatível com timezone de qualquer país
Versão de software anacrônica em relação à data de captura

Inconsistências moderadas (adicionam 0.15–0.25):

Ausência de campos esperados para o Make/Model declarado
Flash/exposição fisicamente implausível
Cadeia temporal com inconsistência menor

Inconsistências fracas (adicionam 0.05–0.10):

EXIF mínimo sem campos de câmera (pode ser redes sociais removendo)
Crop factor com desvio pequeno (pode ser erro de arredondamento do firmware)

A flag suspicious_completeness — EXIF "perfeito demais" — deve ser um modificador leve no score final, não uma penalização forte. Eleva o score em 0.05–0.10 quando todos os campos canônicos estão presentes mas a imagem não tem nenhum sinal de câmera real nos outros módulos.

O que torna este módulo diferente para o Ensemble
Os outros módulos produzem um score contínuo com gradações. O EXIF tende a produzir evidências binárias fortes — ou a equação de exposição fecha ou não fecha, ou o timestamp é temporalmente impossível ou não é. Isso significa que o sub-score de consistência física pode ser muito mais discriminante que o score agregado de presença.
Por isso faz sentido expor sub_scores individuais por camada ao Ensemble: presence_score, physical_consistency_score, software_chain_score. O meta-modelo pode aprender que physical_consistency_score = 0.9 com noise_srm score = 0.1 é um padrão diferente de physical_consistency_score = 0.9 com noise_srm score = 0.8 — e tratar cada combinação de forma adequada.
A outra peculiaridade é a interação com o input_assessment: se a imagem é screenshot ou veio de rede social, o EXIF foi quase certamente removido ou corrompido por razões não relacionadas a síntese. O módulo deve herdar essa informação e reduzir dramaticamente a confiança — não o score, mas a confiança — para não penalizar fotos reais compartilhadas via WhatsApp.