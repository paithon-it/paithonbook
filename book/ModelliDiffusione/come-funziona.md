---
titolo_ricerca: "Diffusione: rumore e ritorno, passo per passo"
descrizione: "Come funziona un modello di diffusione: si aggiunge rumore a
  un'immagine, la rete impara a toglierlo, e si genera tornando dal rumore. Con
  DDIM e U-Net."
---
# Rumore e ritorno: come funziona la diffusione

Proviamo con un gioco. Ti mostro una fotografia su cui ho sparso un pulviscolo
di puntini casuali, e ti faccio una sola domanda: *quanto disturbo ho
aggiunto?* Non ti chiedo di ridipingere la foto, né di dire che cosa
rappresenta, ma soltanto di indicare il pulviscolo, punto per punto. La
richiesta sembra modesta, eppure tutto il metodo si regge su di essa, perché
[chi sa rispondere sa in quale direzione ripulire la foto]{.pt-matita}.
Togliere il disturbo, da solo, non basterà a generare un'immagine, ma la
direzione da seguire sarà proprio quella.

Ora ripetiamo il gioco per mille livelli di rovina, dalla grana appena
percettibile fino al pulviscolo che ha coperto tutta l'immagine. Il numero
mille non ha niente di speciale (con DDIM si scende a un centinaio, o a venti),
ma è quello del lavoro che ha reso famoso il metodo, e per ora lo teniamo. Chi
sa rispondere a *ogni* livello può fare più che restaurare una foto: può
scendere una scala, un gradino alla volta.

Può prendere un pulviscolo qualsiasi e dirsi «questo è il livello mille»; poi
si chiede quanto disturbo c'è sopra, ne toglie un poco e scende al livello
999. Gradino dopo gradino arriva così al livello zero, quello senza
disturbo. Sotto quel pulviscolo non c'era nessuna fotografia, eppure in fondo
alla scala ne compare una nuova, e quale fotografia esca lo decide in buona
parte il rumore di partenza, che è estratto a caso e ogni volta diverso.

Il meccanismo ha due parti: il verso facile, che rovina la fotografia, e il
verso difficile, che la rete impara. La {numref}`fig-diffusione-processo` le
mostra entrambe.

```{figure} ../figures/diffusione-processo.svg
:name: fig-diffusione-processo
:alt: Due file di quattro riquadri, etichettate x0, x1, xt, xT. In alto il processo in avanti, in teal, un paesaggio stilizzato che di riquadro in riquadro si copre di puntini fino a diventare rumore puro, con frecce verso destra. In basso gli stessi quattro riquadri in terracotta e le frecce verso sinistra, ognuna con sopra il simbolo della rete che stima il disturbo, fino a recuperare il paesaggio.
:width: 100%

I due processi della diffusione. L'andata (in alto) segue una procedura fissa
e rovina l'immagine di partenza fino a ridurla a rumore puro; il ritorno (in
basso) risale la catena un gradino alla volta, e a ogni gradino una rete indica
dove si trova il disturbo.
```

## L'andata: rovinare con metodo

Il processo in avanti non si impara: è una procedura fissa, eseguita da un
generatore di numeri casuali. La distruzione, però, è *dosata*: le quantità
sono scelte con cura, perché il ritorno farà affidamento su di esse.

Il disturbo si ottiene sempre allo stesso modo, con numeri estratti a caso
dalla campana di Gauss, la distribuzione normale incontrata nei richiami di
statistica. È la curva che descrive il modo più comune in cui i valori si
distribuiscono attorno a una media: quasi tutti vicini, qualcuno un po’ più
lontano, quasi nessuno lontanissimo. Non è una scelta di comodo,
perché questa curva ha una proprietà rara: [sommando mille numeri estratti da
una campana di Gauss si ottiene ancora un numero estratto da una campana di
Gauss, soltanto più larga]{.pt-matita}. Su questa proprietà si regge tutto il
processo in avanti.

`````{tab} Elementare

Sotto una fotografia in bianco e nero c'è una griglia di numeri: 0 per il nero
e 1 per il bianco. (In pratica si sposta la scala e si usa $-1$ per il nero e
$+1$ per il bianco, così che i valori stiano attorno allo zero come il rumore
che vi si somma; a noi tornano più comodi 0 e 1, e per il ragionamento non
cambia niente.) Seguiamo un solo pixel, un grigio chiaro che vale 0,8. A ogni
passo la procedura compie due operazioni:

1. attenua il valore, moltiplicandolo per un numero appena inferiore a 1. Nel
   passo che prendiamo come esempio questo numero è 0,99, e il pixel scende a
   $0{,}8 \times 0{,}99 = 0{,}792$;
2. gli aggiunge un numero estratto a caso dalla campana di Gauss, dopo averlo
   moltiplicato per un fattore piccolo, qui 0,14. Se l'estrazione dà
   $-0{,}7$, il contributo è $-0{,}7 \times 0{,}14 \approx -0{,}10$, e il pixel
   finisce a circa $0{,}69$. Con un'estrazione diversa, poniamo $+0{,}3$,
   sarebbe finito a circa $0{,}83$.

Il fattore di attenuazione non vale 0,99 a tutti i passi. Al passo 1 la
procedura è delicatissima: il fattore vale 0,99995, così vicino a 1 che
l'effetto non si vede nemmeno. Poi cala, fino a 0,99 al passo 1000. Abbiamo
preso 0,99 come esempio perché è il valore più marcato, quello in cui
l'effetto si vede meglio.

Il numero estratto può essere positivo o negativo, e così il pixel può
scendere sotto lo zero o salire sopra l'uno. Non è un errore: da questo
momento la griglia è soltanto una lista di numeri su cui si calcola, e
tornerà a essere un'immagine da mostrare solo alla fine del viaggio di
ritorno.

Perché serve anche l'attenuazione, e non soltanto il rumore? Prendiamo una
tazza di caffè che resta sempre piena: a ogni giro si toglie un cucchiaino di
caffè e se ne versa uno di latte. Il livello non cambia mai, ma il contenuto
passa, giro dopo giro, dal caffè al latte. Il caffè è l'immagine, il latte è
il rumore, e dopo mille giri nella tazza c'è solo latte. Tenere fermo il
livello evita che i numeri, a forza di sommarsi, diventino enormi e trascinino
con sé tutti i calcoli successivi: la foto viene sporcata, ma i suoi valori
restano della stessa grandezza.

Se il fattore fosse 0,99 a tutti i mille passi, del nostro 0,8 resterebbe
$0{,}8 \times 0{,}99^{1000}$, cioè tre centomillesimi e mezzo: praticamente
nulla. Nella procedura vera il fattore attenua meno nei primi passi, e del
pixel sopravvive circa un centocinquantesimo: del suo 0,8 resta circa mezzo
centesimo. Questo succede a *tutti* i pixel insieme, e alla fine la foto è
diventata un pulviscolo che non conserva nulla di ciò che era.

Questa procedura, però, toglie il caffè fin troppo presto: al passo 700 del
pixel resta l'8%, e gli ultimi passi versano latte nel latte, al punto che se
ne potrebbe saltare fino a un quinto senza perdere granché. Per questo le
procedure proposte in seguito distribuiscono i giri in modo che il caffè cali
a un ritmo più regolare lungo tutta la catena.

Per capire da dove vengono 0,99 e 0,14 bisogna lasciare la tazza, che a questo
punto smette di somigliare alla procedura vera. In una tazza vera, se togli
0,01 di caffè versi 0,01 di latte; nella procedura di latte se ne versa
quattordici volte tanto, e la tazza non trabocca.

La tazza non trabocca perché il rumore estratto a caso non si accumula come
una quantità ordinaria. Se fai mille passi da un metro tutti nella stessa
direzione, ti ritrovi a un chilometro dal punto di partenza; se li fai in
direzioni scelte a caso, ti ritrovi a una trentina di metri, perché ogni passo
annulla in parte quelli precedenti. La trentina è la radice quadrata di mille,
31,6: con i passi a caso non si sommano le lunghezze, ma i loro quadrati (mille
passi da un metro fanno mille «metri quadrati», e la distanza è la radice di
questa somma).

Il pizzico di disturbo versato a ogni giro, estratto a caso, non sa niente
del pixel su cui cade, così come un passo a caso non sa niente dei passi
precedenti, e la tazza obbedisce alla stessa regola: a restare costante è la
somma dei quadrati, $0{,}99^2 + 0{,}14^2
= 0{,}9801 + 0{,}0196 \approx 1$. Per questo, una volta deciso quanto
attenuare, la quantità di latte da versare è già determinata.

Infine, per portare una fotografia al livello di rovina 700 non serve versare
settecento volte. I settecento pizzichi estratti dalla stessa campana, ciascuno
attenuato dai giri successivi, danno sommati ancora un pizzico estratto da
quella campana, soltanto più grosso. Basta allora un unico pizzico grosso al
posto dei settecento, e un'unica moltiplicazione al posto delle settecento
attenuazioni.

`````

`````{tab} Superiore

Il processo diretto è la catena di Markov già definita nell’{doc}`introduzione
ai modelli di diffusione </ModelliDiffusione/overview>`:

$$
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\ \sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\
\beta_t \mathbf{I}\right),
$$

dove $\mathbf{x}_t$ è il dato al passo $t$, $\beta_t \in (0,1)$ è la varianza
del rumore iniettato al passo $t$ e $\mathbf{I}$ è la matrice identità. La
successione $\beta_1, \dots, \beta_T$ è lo **schedule**: in DDPM è lineare, da
$\beta_1 = 10^{-4}$ a $\beta_T = 0{,}02$ su $T = 1000$ passi, con varianze
piccolissime all'inizio e più grandi verso la fine. Il processo non ha
parametri appresi: $q$ è fissata una volta per tutte.

Lo schedule lineare ha un difetto, che la {numref}`fig-diffusione-avanti`
lascia intravedere: a $t = 700$ del segnale resta l'8% dell'ampiezza, e gli
ultimi passi della catena operano su rumore quasi puro, al punto che se ne può
saltare fino a un quinto senza perdite apprezzabili. A bassa risoluzione il
difetto pesa di più. Nichol e Dhariwal {cite}`nichol2021improved` definiscono
allora lo schedule direttamente su $\bar{\alpha}_t$,

$$
\bar{\alpha}_t = \frac{h(t)}{h(0)}, \qquad h(t) = \cos^2\!\Big(\frac{t/T + s}{1+s}\cdot\frac{\pi}{2}\Big), \qquad s = 0{,}008,
$$

con $\beta_t = 1 - \bar{\alpha}_t/\bar{\alpha}_{t-1}$ troncato a $0{,}999$
perché l'ultimo passo non diverga. Con questa scelta $\bar{\alpha}_t$ scende
quasi linearmente nel tratto centrale e resta piatto ai due estremi. Nello
stesso lavoro la varianza del passo inverso non è più fissata, ma viene
appresa come interpolazione in scala logaritmica fra $\beta_t$ e la varianza
della posteriore $\tilde{\beta}_t$; questa scelta migliora la verosimiglianza e
permette di campionare con meno passi.

Definiamo $\alpha_t = 1-\beta_t$ e $\bar{\alpha}_t = \prod_{i=1}^{t}
\alpha_i$. La catena ammette allora una forma chiusa, che passa direttamente da
$\mathbf{x}_0$ a qualunque $\mathbf{x}_t$:

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\ \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\
(1-\bar{\alpha}_t)\, \mathbf{I}\right)
\quad\Longleftrightarrow\quad
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},
$$

con $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. Qui
$\sqrt{\bar{\alpha}_t}$ è la frazione di segnale originale sopravvissuta al
passo $t$, $\bar{\alpha}_t$ la sua varianza e $1-\bar{\alpha}_t$ la varianza
del rumore accumulato.

La forma chiusa esiste perché la somma di gaussiane indipendenti è ancora
gaussiana (richiami di statistica). Componendo un passo dopo l'altro, i
coefficienti del segnale si moltiplicano, mentre la varianza si accumula
secondo la ricorrenza $v_t = \alpha_t\, v_{t-1} + \beta_t$: ogni iniezione di
rumore viene attenuata da tutti i passi successivi, invece di sommarsi tale e
quale. La soluzione della ricorrenza è appunto $1-\bar{\alpha}_t$. Su due
passi, ad esempio, il calcolo è immediato: il rumore di $\mathbf{x}_t$, scritto
in funzione di $\mathbf{x}_{t-2}$, è
$\sqrt{\alpha_t(1-\alpha_{t-1})}\,\boldsymbol{\epsilon}_{t-1} +
\sqrt{1-\alpha_t}\,\boldsymbol{\epsilon}_t$, gaussiano di varianza $\alpha_t -
\alpha_t\alpha_{t-1} + 1 - \alpha_t = 1 - \alpha_t\alpha_{t-1}$, mentre il
segnale è moltiplicato per $\sqrt{\alpha_t\alpha_{t-1}}$. Per induzione si
arriva a $\bar{\alpha}_t$.

I coefficienti sono calibrati in modo che la scala resti stabile: se
$\mathbf{x}_0$ ha varianza unitaria, $\mathrm{Var}(\mathbf{x}_t) =
\bar{\alpha}_t + (1-\bar{\alpha}_t) = 1$ a ogni passo, e per questo il processo
si dice *variance-preserving*. Con lo schedule di DDPM si ha $\bar{\alpha}_T
\approx 4 \cdot 10^{-5}$: al passo finale $q(\mathbf{x}_T \mid \mathbf{x}_0)
\approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ per qualunque $\mathbf{x}_0$, cioè
$\mathbf{x}_T$ è rumore gaussiano puro, indipendente dal dato di partenza.

`````

La catena ammette una scorciatoia: la distribuzione dell'immagine al livello
$t$, sapendo da quale fotografia si è partiti, si scrive con una formula sola,
invece che come il risultato di $t$ passi. È la **forma chiusa**
$q(\mathbf{x}_t \mid \mathbf{x}_0)$, che si legge «$q$ di $\mathbf{x}_t$ dato
$\mathbf{x}_0$». Questa scorciatoia rende il metodo praticabile: al
livello 700 si arriva con una sola estrazione del rumore
$\boldsymbol{\epsilon}$ e una combinazione lineare, invece che con settecento
passi.

Ogni livello $t$ è quindi descritto da due coefficienti: l'ampiezza del segnale
sopravvissuto, $\sqrt{\bar{\alpha}_t}$, e quella del rumore che lo copre,
$\sqrt{1-\bar{\alpha}_t}$. Entrambi sono fissati dallo schedule, la tabella
delle varianze decisa prima ancora di cominciare, e così l'andata è nota in
anticipo, livello per livello. A ogni estrazione cambia
soltanto $\boldsymbol{\epsilon}$, cioè *quali* puntini compaiono; *quanto* sono
forti lo decide il livello. La {numref}`fig-diffusione-avanti` mostra i due
coefficienti a sei livelli.

```{figure} ../figures/diffusione-avanti.svg
:name: fig-diffusione-avanti
:alt: "Sei riquadri affiancati mostrano la stessa figura geometrica alle tacche t = 0, 100, 250, 450, 700 e 1000 del processo di rovina, e si scoprono uno alla volta da sinistra a destra: nel primo il disegno è nitido, nell'ultimo non si distingue più niente. Sotto ogni riquadro due numeri, quanto resta del disegno e quanto disturbo c'è sopra: 1,00 e 0,00; 0,95 e 0,32; 0,72 e 0,69; 0,36 e 0,93; 0,08 e 1,00; 0,01 e 1,00. I due numeri si pareggiano alla terza tacca e si scambiano il posto subito dopo."
:width: 100%

Il verso facile, a sei livelli. Sotto ogni riquadro ci sono i due
coefficienti: quanto disegno è rimasto e quanto disturbo lo copre. I due numeri
non sono parti complementari di un intero, e infatti la loro somma non è 1: a
fare 1 è la somma dei loro quadrati, $0{,}95^2 + 0{,}32^2 \approx 1$. Il dato
più utile della figura è il punto in cui i due coefficienti si incontrano,
poco dopo il livello 250 e non a metà catena: già al livello 450 del disegno
resta un terzo, e da lì in poi i passi aggiungono poco, perché non c'è quasi
più niente da coprire.
```

La figura non mostra il ritorno, cioè la parte difficile: percorrere quei sei
riquadri da destra a sinistra è un compito che nessuna formula sa svolgere, e
per questo serve una rete.

## Il ritorno: indovinare il disturbo

Entra ora in scena l'unica parte che si impara: una rete neurale che riceve
soltanto due ingressi, l'immagine rovinata e il numero del passo a cui è stata
rovinata, e deve rispondere alla domanda del gioco, *quanto rumore è stato
aggiunto?* [Alla rete non si chiede com'era la foto pulita, ma quale rumore la
copre]{.pt-matita}. La scelta è meno ovvia di quanto sembri, e spiega in parte
perché DDPM {cite}`ho2020denoising` funziona così bene. Il nome per esteso è
*Denoising Diffusion Probabilistic Models*, cioè «modelli probabilistici di
diffusione che tolgono il rumore».

Il rumore da indicare è quello della forma chiusa, cioè il
$\boldsymbol{\epsilon}$ con cui l'andata è arrivata al livello $t$ in un colpo
solo. La risposta della rete è una mappa del disturbo, con un numero per
ogni pixel.

`````{tab} Elementare

L'addestramento somiglia a un mazzo di carte per il ripasso, con le soluzioni
scritte sul retro. Una carta si prepara così: pesca una foto vera
dall'archivio, scegli a caso un livello di rovina (poniamo il passo 700 su
1000), estrai il pulviscolo di disturbo e combina i tre ingredienti in un colpo
solo, con la scorciatoia dell'andata. Sul fronte della carta ci sono la foto
rovinata e il numero 700; sul retro c'è il pulviscolo esatto che è stato usato,
che conosciamo alla perfezione perché lo abbiamo fabbricato noi un istante
prima.

La rete guarda il fronte e propone la sua risposta, un numero per ogni pixel.
Poi si gira la carta e si dà il voto: per ogni pixel si misura quanto la
risposta è lontana da quella del retro, si elevano al quadrato tutte queste
distanze, perché un errore conti allo stesso modo in più e in meno, e se ne
calcola la media. Se per un pixel la rete dice 0,3 e il retro dice 0,5, la
distanza è 0,2, e il suo quadrato è 0,04.

Il voto vale zero se la rete ha indovinato tutto, e cresce quanto più sbaglia.
Addestrare la rete vuol dire farlo scendere, ritoccando poco alla volta i
pesi, cioè i milioni di numeri che la rete contiene e che determinano le sue
risposte. Dopo milioni di carte la rete sa rispondere a ogni livello di
rovina.

Sul retro, però, si sarebbe potuta scrivere anche la foto pulita. Perché
proprio il disturbo? A prima vista la foto sembra la domanda più difficile:
davanti alla carta del passo 900, una foto quasi tutta coperta di rumore, la
richiesta «dimmi com'era la foto originale» sembra fatta a un indovino. Ma chi
conosce il disturbo, e sa a quale livello di rovina si trova, ricava la foto:
toglie il disturbo e ingrandisce quello che resta, cioè rifà al contrario le
due operazioni dell'andata. Le due domande sono difficili allo stesso modo, e
al passo 900 la rete non indovina né l'una né l'altra: dà la risposta migliore
che può, e sbaglia un po’.

A fare la differenza è il voto, che conta tutte le carte allo stesso modo: uno
sbaglio da un centesimo pesa tanto sulla carta del passo 10 quanto su quella
del passo 1000. Uno sbaglio sul disturbo e uno sbaglio sulla foto, però, non
valgono lo stesso, e il fattore che converte l'uno nell'altro cambia lungo la
scala. Sulla carta del passo 1000, ad esempio, del disegno sopravvivono poco
più di sei millesimi: per ricavare la foto dal disturbo bisogna dividere per
sei millesimi, cioè moltiplicare per quasi centosessanta, e uno sbaglio da un
centesimo sul disturbo diventa uno sbaglio di più di un'unità e mezza sulla
foto.

Sulla carta del passo 1 la conversione va nel verso opposto: il disturbo
aggiunto è appena un centesimo, e per ricavarlo dalla foto bisogna dividere
per quel centesimo, quindi uno sbaglio piccolo sulla foto diventa cento volte
più grande sul disturbo.

Scegliere che cosa scrivere sul retro vuol dire quindi scegliere quali carte
pesano di più. Con il disturbo sul retro il voto è severo con le carte poco
rovinate, dove uno sbaglio sulla foto conta cento volte tanto, e indulgente
con quelle molto rovinate, dove anche uno sbaglio grosso sulla foto pesa poco:
sono le carte in cui la foto non si potrebbe comunque ricostruire. Con la foto
sul retro succederebbe il contrario. Fra le scelte provate da DDPM, con quel
voto uguale per tutte le carte, quella sul disturbo ha dato le immagini
migliori.
Scrivere la foto sul retro non è sbagliato in sé: funziona altrettanto bene se
nel voto si dà a ogni livello di rovina un peso diverso, scelto apposta per
compensare la conversione.

`````

`````{tab} Superiore

In letteratura questa rete si indica con $\boldsymbol{\epsilon}_\theta$: la
lettera greca epsilon denota il rumore, e il pedice theta ricorda che la stima
dipende dai pesi della rete, che vanno appresi. Con gli ingressi esplicitati,
$\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ si legge «il rumore che la rete
stima nell'immagine $\mathbf{x}_t$, sapendo che siamo al passo $t$».

Il processo inverso si modella con una gaussiana di media appresa:

$$
p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}\!\left(\mathbf{x}_{t-1};\
\boldsymbol{\mu}_\theta(\mathbf{x}_t, t),\ \sigma_t^2 \mathbf{I}\right),
$$

dove $\theta$ sono i parametri della rete e $\sigma_t^2$ è una varianza
fissata, non appresa. DDPM prova due valori, $\sigma_t^2 = \beta_t$ e la
varianza della posteriore $\tilde{\beta}_t =
\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t$, e li trova
sperimentalmente equivalenti sui mille passi. La derivazione adotta il primo,
ma le due scelte smettono di equivalersi con DDIM, quando i passi scendono a
poche decine. Con la seconda scelta si ha $\tilde{\beta}_1 = 0$, e questo
spiega perché all'ultimo passo non si aggiunga rumore fresco.

La scelta di modellare il ritorno con una gaussiana è giustificata dal
risultato di Feller citato in apertura del capitolo: per passi $\beta_t$
piccoli, il vero inverso $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ è
approssimativamente gaussiano. Il contributo chiave di Ho, Jain e Abbeel
{cite}`ho2020denoising` è la riparametrizzazione della media: invece di far
predire alla rete direttamente $\boldsymbol{\mu}_\theta$ (o la ricostruzione
$\hat{\mathbf{x}}_0$), la si scrive in funzione del rumore stimato,

$$
\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t -
\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right),
$$

dove $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ è la stima del rumore
$\boldsymbol{\epsilon}$ usato per produrre $\mathbf{x}_t$ dalla forma chiusa.
Con questa parametrizzazione l'addestramento si riduce alla minimizzazione di
un errore quadratico medio:

$$
\mathcal{L}_{\text{semplice}}(\theta) = \mathbb{E}_{\mathbf{x}_0,\, \boldsymbol{\epsilon},\, t}
\left[\, \big\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\big(
\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},\ t
\big) \big\rVert^2 \,\right],
$$

dove $\mathbf{x}_0$ è un dato del training set, $t$ è uniforme su $\{1, \dots,
T\}$ e $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. Si
campiona una tripla, si costruisce $\mathbf{x}_t$ in un colpo solo con la
forma chiusa, senza percorrere la catena, e si confrontano il rumore vero e
quello predetto.

Predire $\boldsymbol{\epsilon}$, predire $\boldsymbol{\mu}$ e predire il dato
pulito sono formulazioni legate da relazioni affini: dato $\mathbf{x}_t$,
ciascuna si ricava dalle altre, ad esempio $\hat{\mathbf{x}}_0 =
(\mathbf{x}_t -
\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}_\theta)/\sqrt{\bar{\alpha}_t}$.
Come problemi di regressione, però, non sono equivalenti. Il bersaglio
$\boldsymbol{\epsilon}$ ha distribuzione $\mathcal{N}(\mathbf{0}, \mathbf{I})$
*a ogni* $t$, quindi il suo errore quadratico ottimo per componente non supera
1, che è l'errore di chi risponde $\mathbf{0}$. Per $t$ grande l'errore ottimo è
vicino a 0, perché $\mathbf{x}_t \approx \boldsymbol{\epsilon}$ e il rumore si
legge dal dato. Per $t$ piccolo è vicino a 1 nelle direzioni in cui i dati
hanno varianza non trascurabile, dove il rumore è una traccia minuscola sopra
un segnale che varia molto di più, e resta piccolo nelle direzioni in cui i
dati non variano. Per una componente gaussiana di varianza $s^2$ l'errore
ottimo vale $\bar{\alpha}_t s^2/(\bar{\alpha}_t s^2 + 1 - \bar{\alpha}_t)$, e
va da 1 a 0 al crescere di $t$. Anche l'errore sul dato pulito ha un tetto, la
varianza dei dati, che è l'errore di chi risponde con la media. Le due
regressioni si distinguono per il fattore che converte un errore nell'altro,

$$
\lVert\mathbf{x}_0 - \hat{\mathbf{x}}_0\rVert^2 = \frac{1-\bar{\alpha}_t}{\bar{\alpha}_t}\,
\lVert\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\rVert^2 ,
$$

che vale circa $10^{-4}$ a $t = 1$ e $2{,}5 \cdot 10^4$ a $t = T$, cioè circa
$157^2$. Ne segue che a $t$ grande un errore piccolo sul rumore diventa un
errore grande sul dato, mentre a $t$ piccolo un errore piccolo sul dato
diventa un errore grande sul rumore.

L'ablazione di DDPM su questo punto va letta con attenzione, perché afferma
qualcosa di più ristretto del consueto «predire il rumore è meglio». A parità
di obiettivo e di varianza, cioè addestrando entrambe sul bound variazionale
completo con $\sigma_t^2$ fissata, le due parametrizzazioni si equivalgono. Il
salto di qualità arriva soltanto dalla *coppia* formata da
$\boldsymbol{\epsilon}$ e dalla $\mathcal{L}_{\text{semplice}}$, mentre la
coppia speculare, $\boldsymbol{\mu}$ con la loss semplificata, è segnalata
nell'articolo come instabile in addestramento. In definitiva, fra le due
parametrizzazioni che l'articolo confronta,
$\boldsymbol{\epsilon}$ è l'unica con cui la loss semplificata addestri con
successo.

Non è però l'unica in assoluto: anche predire il dato pulito o la velocità
$\mathbf{v}$ con una loss quadratica funziona, purché si scelga il peso sui
livelli di rumore, ed è la scelta adottata nella distillazione e in Stable
Diffusion 2 {cite}`salimans2022progressive`. La {doc}`sezione sul limite
continuo </ModelliDiffusione/sde-e-ode>` mostra che le parametrizzazioni
differiscono soltanto per quel peso.

`````

## Generare: il viaggio dal rumore all'immagine

Terminato l'addestramento, il generatore è pronto, e non ha bisogno di nessuna
foto di partenza: si estrae a caso rumore puro,
$\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, e si percorre la
catena all'indietro, un gradino alla volta, con una valutazione della rete per
ogni gradino. Ogni gradino si compone di tre operazioni: la **correzione**,
che sottrae una frazione del rumore stimato dalla rete; la **riscalatura**,
che moltiplica tutto ciò che resta per $1/\sqrt{\alpha_t}$, un numero appena
superiore a 1; e il **rimescolamento**, che somma rumore appena estratto a
caso.

```{figure} ../figures/diffusione-denoising.gif
:name: fig-diffusione-denoising
:alt: "Animazione: un quadrato di rumore casuale in scala di grigi si trasforma progressivamente, attraverso sei stati etichettati t = 1000, 800, 600, 400, 200 e 0, nella cifra 3 disegnata in pixel art. Sotto il quadrato resta ferma la formula del passo inverso. Il rumore non cala in modo liscio: resta fitto fino a t = 600 e la cifra affiora solo verso t = 400."
:width: 70%

Il processo inverso su una cifra: a ogni passo la rete indica dov'è il
disturbo, se ne toglie una piccola parte, si amplifica ciò che resta e si
aggiunge disturbo nuovo. Nessuno ha disegnato il 3: la cifra è emersa da mille
rimescolamenti.
```

La {numref}`fig-diffusione-denoising` mostra alcune istantanee di un percorso
che nel DDPM originale richiede mille passi. Il meccanismo, però, non è una
ripulitura progressiva: [per quasi tutto il viaggio il rumore aggiunto dal
rimescolamento è molto più grande di quello sottratto]{.pt-matita}, e
l'immagine emerge per un'altra via. Lo si vede anche nell'animazione, dove il
disturbo non cala gradualmente, ma resta a lungo e scompare tardi.

`````{tab} Elementare

Generare un'immagine è un rituale di tre mosse, ripetuto mille volte. Si parte
da un pulviscolo appena estratto, mai visto prima; poi, dal passo
1.000 al passo 1, a ogni gradino:

1. correggi: mostra alla rete la schermata e il numero del passo, fatti
   indicare dov'è il disturbo e cancellane una scheggia;
2. alza il volume di tutto ciò che c'è sullo schermo, moltiplicandolo per un
   numero appena superiore a 1: al passo 1000 è 1,010, al passo 1 è 1,00005.
   Sono i numeri dell'andata rovesciati (là si moltiplicava per 0,99 e per
   0,99995), perché questa mossa è l'attenuazione dell'andata rifatta al
   contrario. Salgono insieme l'immagine che sta sotto e il rumore che la
   copre;
3. rimescola: ci getta sopra una manciata di rumore nuovo, estratto in quel
   momento. All'ultimo passo, e soltanto lì, questa terza mossa si salta.

Se la rete ha appena indicato tutto il disturbo, perché cancellarne solo una
scheggia, invece di toglierlo tutto e finire in un passo solo? Perché
togliendolo tutto si otterrebbe sempre lo stesso tipo di immagine: una macchia
sfocata, la media di tutte le fotografie compatibili con quel pulviscolo.
Davanti a una schermata piena di rumore la rete non sa se sotto c'è un gatto o
un muro, e risponde con un compromesso fra tutte le possibilità. Con la
scheggia si toglie solo quel poco su cui il compromesso è affidabile; poi si
rimescola, e si interroga di nuovo la rete.

Le proporzioni fra le tre mosse vanno contro l'intuizione. Al passo 500, a
metà viaggio, la scheggia cancellata sposta il valore tipico di un pixel di
0,0105, mentre la manciata di rumore nuovo lo sposta di 0,1002, cioè nove
volte e mezzo tanto. Il rapporto resta di quest'ordine per quasi tutto il
percorso: per i primi novecento passi su mille la manciata è dalle sette alle
dieci volte più grande della scheggia, e soltanto nell'ultimo decimo si riduce
fino a pareggiarla. Sull'ultimo gradino, infine, sparisce del tutto.

Come può emergere un'immagine, allora, se a ogni passo si toglie poco e si
rimette molto? Quello che conta è la *direzione*. La scheggia è mirata: non
punta sempre dalla stessa parte, perché il disturbo si sposta e la rete lo
insegue, ma punta dalla parte giusta, e così i suoi effetti si sommano
invece di annullarsi. La manciata è estratta a caso, ogni volta in
una direzione diversa, come nella storia dei passi a caso: mille spinte di
questo tipo si annullano a vicenda e ti lasciano più o meno dove sei, mentre
mille spinte concordi ti portano lontano.

Intanto il volume sale a ogni passo, e nessuna mossa lo contrasta: a forza di
moltiplicare per quei numeri appena superiori a 1, sull'intera catena tutto
ciò che sta sullo schermo diventa centocinquanta volte più grande. È il
fattore dell'andata rovesciato (là del pixel sopravviveva un
centocinquantesimo, qui si torna alla grandezza piena), e vale tanto per il
disegno che si va formando quanto per il disturbo che lo copre. Sul disturbo,
però, e soltanto su di esso, agisce anche la scheggia.

Prendiamo il passo 500, dove il livello di disturbo è 0,9599. Il volume lo
alza di cinque millesimi, la scheggia lo abbassa di poco più di un centesimo,
e la manciata nuova lo rialza di altri cinque millesimi: molto meno del decimo
di cui sposta da sola un pixel, perché va in una direzione a caso e si somma
solo in parte a quello che c'era. Il risultato netto porta il disturbo a
0,9595, quattro decimillesimi in meno: una differenza minima, ma sempre nello
stesso verso.
Mille differenze minime nello stesso verso si accumulano, e alla fine il
disturbo è cento volte più piccolo di com'era, invece che centocinquanta volte
più grande.

Questo ragionamento vale finché la rete indovina il disturbo, cioè per quasi
tutta la catena. Negli ultimi passi il disturbo rimasto è così sottile che
l'errore della rete è grande quasi quanto il disturbo stesso, e la scheggia
smette di puntare nella direzione giusta.

Il disegno, invece, riceve l'aumento di volume senza nulla che lo compensi.
Sotto il pulviscolo di partenza non c'era nessun disegno: lo depositano le
schegge, un poco a ogni passo, e ogni parte depositata viene ingrandita da
tutti i passi che restano. Per questo ciò che si decide presto pesa sul
risultato molto più di ciò che si decide tardi. Nel complesso, lungo il
viaggio, il disegno cresce di centocinquanta volte e il disturbo cala di cento:
rispetto al disturbo che lo copre, il disegno è diventato quindicimila volte
più forte.
L'immagine non è stata ripulita un velo alla volta: è cresciuto il volume di
ciò che via via si andava decidendo, mentre il disturbo calava di pochissimo a
ogni passo.

Il rimescolamento, quindi, non è un difetto da tollerare. La procedura non
dice «da qui vai lì», ma «da qui estrai a caso dove andare, in questa zona», e
il rumore nuovo *è* quell'estrazione: toglierlo da questa procedura vorrebbe
dire eseguirla in modo sbagliato, con risultati peggiori. Ne segue anche che il
risultato cambia a ogni esecuzione per due motivi invece che per uno: il
pulviscolo di partenza è diverso, e sono diversi gli scossoni, cioè le manciate
di rumore nuovo. Lo svantaggio, invece, è evidente: mille valutazioni della
rete per *ogni* immagine, mentre una GAN genera con una valutazione sola.

`````

`````{tab} Superiore

Il campionamento *ancestrale* di DDPM percorre la catena inversa da $t = T$ a
$t = 1$: si parte da $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ e
si itera

$$
\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t -
\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right)
+ \sigma_t \mathbf{z},
\qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

dove il primo termine è la media appresa $\boldsymbol{\mu}_\theta(\mathbf{x}_t,
t)$ e $\sigma_t \mathbf{z}$ è rumore fresco con $\sigma_t = \sqrt{\beta_t}$. Al
passo finale, $t = 1$, si pone $\mathbf{z} = \mathbf{0}$ e si restituisce la
media.

I tre termini del passo hanno ampiezze molto diverse, e il loro rapporto
smentisce la descrizione a parole che di solito accompagna il passo. Il rumore
stimato viene sottratto con coefficiente
$\beta_t / (\sqrt{\alpha_t}\sqrt{1-\bar{\alpha}_t})$, mentre quello fresco
viene iniettato con deviazione standard $\sigma_t = \sqrt{\beta_t}$; il
rapporto fra i due è

$$
\frac{\sigma_t}{\beta_t / \big(\sqrt{\alpha_t}\sqrt{1-\bar{\alpha}_t}\big)}
= \frac{\sqrt{\alpha_t\,(1-\bar{\alpha}_t)}}{\sqrt{\beta_t}},
$$

che con lo schedule di DDPM vale fra 7 e 10 per i primi novecento passi della
generazione, cioè da $t = 1000$ fino a $t = 100$ (7,0 a $t = 1000$, 9,5 a
$t = 500$, 9,7 a $t = 250$, 7,0 a $t = 100$, con il massimo di 10,0 attorno a
$t = 350$). Per il novanta per cento del viaggio, dunque, il rumore iniettato
sposta il punto di quasi un ordine di grandezza più della correzione. Il
rapporto diminuisce soltanto nella parte finale: negli ultimi cento passi
scende fino a $\sqrt{\alpha_1} \approx 1$, e a $t = 1$ il rimescolamento è
assente. La correzione arriva a pesare quanto il rimescolamento solo alla
fine, quando l'immagine è già decisa.

Il livello di rumore scende poco per volta, e la ragione sta nel modo in cui i
tre contributi si compongono, non nella loro ampiezza. Il calcolo che segue
suppone una rete perfetta, $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) =
\boldsymbol{\epsilon}$, cioè applica il passo di DDPM a un $\mathbf{x}_t$ di
cui si conosce l'origine. È il solo modo di separare segnale e rumore, e
descrive bene la parte alta della catena, dove la rete indovina quasi tutto;
negli ultimi passi l'errore della rete sul rumore si avvicina
all'ampiezza del rumore stesso, e la correzione smette di essere allineata.

Scomponiamo il passo $t = 500$, dove il rumore presente ha deviazione standard
$0{,}9599$. La riscalatura per $1/\sqrt{\alpha_t}$ lo alza di $+0{,}0049$; la
correzione lo abbassa di $-0{,}0105$, cioè di tutto il proprio valore, perché
è allineata al rumore presente; l'iniezione lo rialza di $+0{,}0052$, molto
meno del proprio $0{,}1002$, perché è indipendente e si somma in varianza. Il
risultato netto è $-0{,}0004$, quattro decimillesimi, contro un $\sigma_t$ di
$0{,}1$. La correzione prevale sulle altre due mosse, ma per un margine
minimo.

La riscalatura, invece, amplifica il segnale, che nessuno degli altri due
termini tocca, e a ogni passo porta $\sqrt{\bar{\alpha}_t} \to
\sqrt{\bar{\alpha}_{t-1}}$. Dall'estremo rumoroso della catena fino a $t = 1$
il rapporto fra l'ampiezza del segnale e quella del rumore passa da
$\sqrt{\bar{\alpha}_T / (1-\bar{\alpha}_T)} = 0{,}0064$ a $\sqrt{\bar{\alpha}_1
/ (1-\bar{\alpha}_1)} = 100$, cioè cresce di circa $15\,700$ volte: un fattore
157 viene dall'amplificazione del segnale e uno di 100 dalla riduzione del
rumore. Descrivere il campionamento come «togliere un velo di rumore alla
volta» rende quindi conto di circa metà del guadagno, contato in ordini di
grandezza, e di circa un decimo dello spostamento (a $t = 500$ la correzione
vale $0{,}0105$ su uno spostamento complessivo di $0{,}1007$), e tace la
riscalatura, che è l'altra metà.

Il rapporto considerato è quello fra le due ampiezze, non fra le due potenze,
mentre la letteratura di solito sceglie le potenze: chi lo definisce come
$\bar{\alpha}_t/(1-\bar{\alpha}_t)$ trova il quadrato dei numeri appena
scritti. Qui servono le ampiezze, perché è in ampiezza che si misurano le tre
mosse, e la {doc}`sezione sui campionatori veloci
</ModelliDiffusione/campionatori-veloci>` mantiene la stessa scelta quando ne
prende il logaritmo.

Durante la generazione il «segnale» ha un significato diverso: la scomposizione
appena fatta è quella delle marginali $q(\mathbf{x}_t \mid \mathbf{x}_0)$, e
presuppone un $\mathbf{x}_0$ che in quel momento non esiste ancora. In
$\mathbf{x}_T$ non c'è nessuna immagine nascosta: il campionatore la
costruisce, e a ogni passo la correzione introduce la sola componente non
casuale dello spostamento. La riscalatura amplifica dunque ciò che le
correzioni precedenti hanno già depositato, non un contenuto preesistente; e
siccome l'amplificazione è cumulativa, ciò che si decide presto pesa sul
risultato molto più di ciò che si decide tardi.

Il termine stocastico è quindi una parte essenziale del passo, e per quasi
tutto il viaggio è il più grande dei tre. Il processo inverso è esso stesso
una catena di distribuzioni, non una funzione deterministica, e campionare da
$p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ richiede sia la media sia il
rumore di varianza $\sigma_t^2$. Il costo computazionale è esplicito: $T$
valutazioni complete della rete per ogni campione, con $T = 1000$, cioè tre
ordini di grandezza in più di una GAN, che genera con una singola passata in
avanti.

`````

## Sotto il cofano: da dove viene il voto, e che cosa impara la rete

Restano due domande. La prima riguarda il voto dato alla rete, che misura
soltanto la distanza fra il disturbo indicato e quello vero: è una scelta
fortunata, o discende da un principio? La seconda è più profonda: che cosa
impara la rete, oltre a rispondere bene al gioco?

`````{tab} Elementare

Alla prima domanda la risposta è che il voto discende da un principio. Il
percorso che porta dal principio al voto, però, non è così diretto come il
racconto fatto finora lascia pensare.

Chi costruisce modelli che generano cose nuove parte quasi sempre dalla
stessa idea. Il modello è, in fondo, una macchina che assegna a ogni immagine
possibile una probabilità di uscire; si prendono allora le fotografie vere
dell'archivio e si regolano i pesi finché la macchina non dichiara *quelle*
le più probabili di tutte. L'idea è ragionevole: se il modello ritiene
probabile ciò che nel mondo esiste davvero, quando genera produrrà cose dello
stesso genere.

Applicata alla nostra catena di mille passi, dopo parecchi calcoli, quell'idea
si riduce a «misura la distanza fra il disturbo indicato e quello vero», un
livello di rovina alla volta. A questo DDPM aggiunge un ritocco suo, che
riguarda il peso dei livelli.

Nel voto che il principio detta, infatti, i mille livelli non contano allo
stesso modo: quelli quasi puliti, dove ripulire è facile, peserebbero una
cinquantina di volte più di quelli pieni di rumore. DDPM li fa contare tutti
allo stesso modo, e così dà importanza ai passi difficili da ripulire, che nel
voto del principio contavano pochissimo. (Qui si confrontano due modi di pesare
lo stesso voto sul disturbo; non si torna a confrontare la domanda sul disturbo
con quella sulla foto, che era la conversione vista prima.) Il voto di DDPM non
è quindi quello che il principio detta, ma una sua versione riequilibrata a
mano; e il voto del principio, seguito alla lettera, dà immagini peggiori.

Lo svantaggio si vede là dove il principio faceva la sua promessa: il modello
riequilibrato dichiara le fotografie vere dell'archivio meno probabili di
quanto faccia il modello fedele al principio. [Il
modello riequilibrato genera immagini migliori, ma giudica peggio quelle
vere]{.pt-matita}.

La risposta alla seconda domanda è più bella. Immagina una mappa sterminata in
cui ogni punto è un'immagine possibile, cioè una combinazione qualsiasi di
pixel, anche la più assurda. Ora assegna a ogni punto un'altezza: la
*credibilità* di quell'immagine, cioè quanto somiglia a una
fotografia vera. Le immagini sensate (gatti, muri, volti) formano poche
colline sparse; tutto il resto, cioè quasi tutto, è una pianura bassa e
infinita.

Allenandosi a indicare il disturbo, la rete impara senza saperlo il **verso
della salita**: in ogni punto della mappa, la direzione in cui spostarsi per
guadagnare quota, cioè per rendere l'immagine un po’ più credibile. Questa
direzione cambia da punto a punto: invece di un nord unico, uguale dappertutto
come quello di una bussola, c'è un cartello diverso a ogni incrocio, che
indica dove si sale *da lì*. Generare vuol dire allora partire da un punto
qualsiasi della pianura e seguire i cartelli a piccoli passi, con in mezzo gli
scossoni del rimescolamento. Per anni due scuole hanno lavorato in parallelo,
una con l'idea «insegniamo a togliere il rumore» e l'altra con l'idea
«insegniamo il verso della salita», finché non si è capito che costruivano lo
stesso oggetto con due linguaggi diversi.

`````

`````{tab} Superiore

**Da dove viene la loss.** Come per ogni modello a variabili latenti, la
log-verosimiglianza $\log p_\theta(\mathbf{x}_0)$ (l’*evidenza*) non si può
calcolare direttamente, ma ammette un limite inferiore variazionale (ELBO).
Poiché $\mathcal{L}$ si minimizza, si lavora con il suo opposto,
$\mathcal{L}_{\text{var}} = -\mathrm{ELBO}$, che è un limite *superiore* della
log-verosimiglianza negativa. Questa quantità si decompone in $T-1$ divergenze
KL, una per ciascun passo interno della catena, più due termini di bordo: una
ricostruzione $-\log p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1)$ e un confronto
con il prior, $D_{KL}\big(q(\mathbf{x}_T \mid
\mathbf{x}_0)\,\|\,p(\mathbf{x}_T)\big)$, che non contiene parametri e si può
ignorare.

Ogni KL confronta la posteriore condizionata al dato, $q(\mathbf{x}_{t-1} \mid
\mathbf{x}_t, \mathbf{x}_0)$, con il passo appreso $p_\theta(\mathbf{x}_{t-1}
\mid \mathbf{x}_t)$. La posteriore condizionata non va confusa con l'inverso
vero $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ incontrato prima, che è gaussiano
solo per approssimazione: condizionando anche a $\mathbf{x}_0$, la
distribuzione diventa gaussiana *esatta*. Per il teorema di Bayes, infatti, è
proporzionale a $q(\mathbf{x}_t \mid \mathbf{x}_{t-1})\,q(\mathbf{x}_{t-1} \mid
\mathbf{x}_0)$ (la proprietà di Markov toglie $\mathbf{x}_0$ dal primo
fattore), cioè al prodotto di due gaussiane in $\mathbf{x}_{t-1}$, e
completando il quadrato si ottiene

$$
q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}\!\big(\mathbf{x}_{t-1};\ \tilde{\boldsymbol{\mu}}_t,\ \tilde{\beta}_t \mathbf{I}\big),
\qquad
\tilde{\boldsymbol{\mu}}_t = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1-\bar{\alpha}_t}\,\mathbf{x}_0 + \frac{\sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\,\mathbf{x}_t ,
$$

con la $\tilde{\beta}_t$ già vista. Sostituendo
$\mathbf{x}_0 = (\mathbf{x}_t -
\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon})/\sqrt{\bar{\alpha}_t}$
si ottiene
$\tilde{\boldsymbol{\mu}}_t = \frac{1}{\sqrt{\alpha_t}}\big(\mathbf{x}_t -
\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}\big)$,
ed è da qui che viene la forma di $\boldsymbol{\mu}_\theta$ scelta in
precedenza, che riproduce $\tilde{\boldsymbol{\mu}}_t$, con
$\boldsymbol{\epsilon}_\theta$ al posto di $\boldsymbol{\epsilon}$. Fra due
gaussiane isotrope di varianze fissate la KL vale, a meno di una costante,
$\lVert \tilde{\boldsymbol{\mu}}_t - \boldsymbol{\mu}_\theta \rVert^2 /
(2\sigma_t^2)$,
e le due medie differiscono soltanto nel rumore:

$$
\mathcal{L}_{t-1} = \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\Big[\lambda_t\,\big\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\big\rVert^2\Big] + C,
\qquad
\lambda_t = \frac{\beta_t^2}{2\sigma_t^2\,\alpha_t\,(1-\bar{\alpha}_t)} .
$$

La $\mathcal{L}_{\text{semplice}}$ è questo obiettivo con tutti i pesi posti
a 1: non è più un bound, ma una sua versione ripesata, che nella pratica
produce campioni migliori {cite}`ho2020denoising`.

La riponderazione toglie all'obiettivo la proprietà da cui la derivazione era
partita, il legame con la verosimiglianza. Il peso $\lambda_t$ che l'ELBO
assegna al passo $t$, con lo
schedule di DDPM e la varianza $\sigma_t^2 = \beta_t$ scelta in precedenza,
vale $0{,}500$ al passo 1 contro $0{,}0102$ al passo 1000. (A rigore, a
$t = 1$ il termine è la ricostruzione
$-\log p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1)$, che DDPM approssima con la
stessa forma.) Porre tutti i pesi a 1 significa moltiplicare per circa
cinquanta il peso relativo dei passi ad alto rumore rispetto a quelli quasi
puliti. La scelta è voluta, e Ho e colleghi la dichiarano: la loss
semplificata sottopesa i termini a $t$ piccolo, «così che la rete possa
concentrarsi sui compiti di denoising più difficili a $t$ grande».

Il peso, però, non cambia il minimo ideale. Poiché $t$ è un ingresso della
rete, ciascun termine della somma è minimizzato dalla stessa funzione,
$\boldsymbol{\epsilon}^*(\mathbf{x}_t, t) =
\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, qualunque peso gli si
attribuisca: con capacità illimitata i due obiettivi hanno lo stesso ottimo
{cite}`lai2026principles`. I pesi decidono invece dove una rete finita impiega
la propria capacità e quanto è rumoroso il gradiente. Di conseguenza un
modello addestrato con $\mathcal{L}_{\text{semplice}}$ non massimizza più la
verosimiglianza: la sua verosimiglianza è misurabilmente peggiore di quella
dello stesso modello addestrato sul bound vero, e resta lontana da quella dei
modelli autoregressivi, come gli autori dichiarano esplicitamente. Questo
compromesso spiega un tratto controintuitivo della famiglia: [i modelli di
diffusione producono campioni migliori dei modelli che ottimizzano la
verosimiglianza, pur avendo verosimiglianze peggiori]{.pt-matita}.

**Cosa impara la rete.** Dalla forma chiusa dell'andata segue
$\nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t \mid \mathbf{x}_0) =
-\boldsymbol{\epsilon} / \sqrt{1-\bar{\alpha}_t}$: il rumore iniettato è, a
meno di un fattore, il gradiente della log-densità *condizionata al dato di
partenza*. Il passaggio alla densità marginale $q(\mathbf{x}_t)$ è un risultato
a sé, non un corollario. Il minimo della loss quadratica è la {doc}`media
condizionata </RetiNeurali/da-dove-viene-la-loss>`
$\boldsymbol{\epsilon}^*(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon}
\mid \mathbf{x}_t]$, e si può dimostrare (è il *denoising score matching* di
Vincent {cite}`vincent2011connection`) che questa media vale

$$
\boldsymbol{\epsilon}^*(\mathbf{x}_t, t) = -\sqrt{1-\bar{\alpha}_t}\;
\nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t),
$$

dove $\nabla_{\mathbf{x}_t} \log q(\mathbf{x}_t)$, il gradiente della
log-densità dei dati rumorosi, è detto **score** (in italiano *punteggio*) e
indica in ogni punto la direzione in cui la densità cresce più rapidamente,
verso le regioni più probabili.

È la prospettiva *score-based* di Yang Song e Stefano Ermon, che nel 2019
addestrano una sola rete a stimare lo score su una scala geometrica di livelli
di rumore e campionano con una dinamica di Langevin, un livello di rumore dopo
l'altro, dal più alto al più basso {cite}`song2019generative`. Song e colleghi
completano questa prospettiva nel 2021 {cite}`song2021score`: l'andata è la
discretizzazione di un'equazione differenziale stocastica (SDE) che diffonde i
dati nel rumore, e la SDE inversa, quella che genera, dipende dai dati
soltanto attraverso lo score. DDPM e i modelli score-based risultano così
discretizzazioni di due SDE della stessa famiglia: DDPM di quella che conserva
la varianza (VP), Song ed Ermon di quella che la lascia esplodere (VE). Le due
si convertono l'una nell'altra riscalando lo stato.

Per la linearità della media condizionata, dalla stessa
$\boldsymbol{\epsilon}^*$ si ricava anche la media a posteriori del dato di
partenza,

$$
\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t] = \frac{\mathbf{x}_t -
\sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}^*(\mathbf{x}_t, t)}
{\sqrt{\bar{\alpha}_t}} ,
$$

cioè il risultato di un salto diretto all'arrivo, in un passo solo. A $t$
grande questa media è un'immagine sfocata, perché mescola tutti i dati
compatibili con $\mathbf{x}_t$; per questo il campionamento ne prende a ogni
passo solo una parte, e poi rimescola.

`````

## Accelerare il ritorno: DDIM

Mille passi per un'immagine sono tanti, e la prima scorciatoia importante
arriva presto: nell'ottobre del 2020, a meno di quattro mesi da DDPM, Jiaming
Song, Chenlin Meng e Stefano Ermon propongono i *Denoising Diffusion Implicit
Models* (DDIM) {cite}`song2021denoising`.

La promessa è notevole: [con lo stesso modello già addestrato, senza
riaddestrarlo, si ottengono campioni di qualità paragonabile in un centinaio di
passi invece che in mille]{.pt-matita}, o anche in venti, se si accetta una
certa perdita di qualità. La generazione diventa quindi dieci volte più veloce
nel primo caso e cinquanta nel secondo, che sono gli estremi dell'intervallo
dichiarato dagli autori.

`````{tab} Elementare

DDIM scopre che la scala di mille gradini non è l'unica che porta fino al
livello zero. Ne esiste un'intera famiglia: procedure diverse, che
attraversano gli stessi livelli di rovina e si possono percorrere con la
stessa rete già addestrata, senza cambiarla in nulla. La procedura di DDPM,
con i suoi scossoni, è una di queste, e nella famiglia ce n'è anche una che
non ne ha nessuno.

Questo scioglie l'apparente contraddizione con quanto detto sul
rimescolamento. Gli scossoni facevano parte della definizione del passo, ma di
*quella* procedura; DDIM ne usa un'altra, in cui il passo non è un'estrazione
a caso ma un calcolo: da un punto si arriva a un solo punto, determinato.
Togliendo gli scossoni non si esegue male DDPM, ma si esegue
correttamente una procedura diversa. Questa procedura non deve imitare passo
per passo una catena, e per questo si può percorrere a salti: qualche decina
di fermate scelte (venti, cinquanta, cento) invece di mille.

I salti e gli scossoni, però, vanno poco d'accordo. In un salto lungo lo
scossone va dosato per tutto il tratto saltato, e diventa troppo grande perché
le poche correzioni rimaste lo riassorbano. Per questo, meno scossoni ha la
procedura, meglio sopporta i salti lunghi: la procedura senza scossoni è la
più robusta, quella con gli scossoni pieni di DDPM la più fragile, e in mezzo
c'è una gradazione. Meno fermate si fanno, più tempo si risparmia, ma peggiore
viene l'immagine: è un compromesso, che si regola scegliendo il numero di
fermate.

Nella procedura senza scossoni qualcosa si perde: la varietà delle immagini
non viene più da due fonti, ma da una sola. In DDPM dallo stesso pulviscolo di
partenza escono ogni volta immagini diverse, perché sono diversi gli scossoni;
in DDIM, invece, dallo stesso pulviscolo esce sempre la stessa immagine, e la
varietà è affidata interamente all'estrazione iniziale.

Questa perdita si rivela anche un vantaggio. Il pulviscolo di partenza diventa
una specie di codice dell'immagine: quel particolare insieme di puntini, e
soltanto quello, produce quella figura. Siccome un codice è una lista di
numeri, si può passare da un codice all'altro un poco per volta, chiedendo a
ogni tappa l'immagine corrispondente: si ottiene così un volto che si trasforma
con continuità in un altro, invece di due immagini senza alcun legame fra loro.

`````

`````{tab} Superiore

L'osservazione chiave è che $\mathcal{L}_{\text{semplice}}$ dipende dal
processo in avanti soltanto attraverso le marginali $q(\mathbf{x}_t \mid
\mathbf{x}_0)$, e mai attraverso la struttura congiunta della catena. Esiste
allora un'intera famiglia di processi non markoviani con le *stesse* marginali,
per i quali la rete già addestrata è altrettanto valida, e Song, Meng ed Ermon
la parametrizzano con un grado di stocasticità $\eta$. Il passo da $t$ al
livello successivo $s < t$, che è il precedente sulla catena o il prossimo di
una sottosequenza, è

$$
\begin{gathered}
\mathbf{x}_s = \sqrt{\bar{\alpha}_s}\,\hat{\mathbf{x}}_0
+ \sqrt{1-\bar{\alpha}_s-\sigma_t^2(\eta)}\;\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)
+ \sigma_t(\eta)\,\mathbf{z},
\\[4pt]
\sigma_t(\eta) = \eta\,\sqrt{\frac{1-\bar{\alpha}_s}{1-\bar{\alpha}_t}}\,
\sqrt{1-\frac{\bar{\alpha}_t}{\bar{\alpha}_s}},
\end{gathered}
$$

dove $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\,
\boldsymbol{\epsilon}_\theta)/\sqrt{\bar{\alpha}_t}$ è la stima del dato
pulito e $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. Il passo stima
$\mathbf{x}_0$, lo riporta al livello $s$ e compone il rumore che a quel
livello gli spetta in parte con la direzione già stimata e in parte, nella
misura fissata da $\eta$, con rumore fresco {cite}`song2021denoising`. Per
$\eta = 1$ e $s = t-1$ si ha $\sigma_t^2 = \tilde{\beta}_t$, e si ritrova il
campionamento ancestrale di DDPM nella variante con la varianza della
posteriore, non in quella con $\sigma_t^2 = \beta_t$ adottata in precedenza.
Per $\eta = 0$ il passo diventa deterministico, e dato $\mathbf{x}_T$ l'uscita
$\mathbf{x}_0$ è una funzione, non un campione.

A questo punto la distinzione fra le due varianti, irrilevante sui mille passi,
diventa decisiva: a una cinquantina di passi la scelta $\sigma_t^2 = \beta_t$
produce campioni molto peggiori di quelli della variante con $\tilde{\beta}_t$,
che a sua volta è peggiore del caso deterministico. Per questo DDIM è una
scoperta, e non una semplice scorciatoia: accorciare la catena richiede di
cambiare quanto rumore si rimette a ogni gradino, oltre che di saltarne
qualcuno.

Poiché la generazione non deve più simulare fedelmente una catena markoviana
passo per passo, può percorrere una sottosequenza $\tau_1 < \dots < \tau_S$ di
$\{1, \dots, T\}$ con $S \ll T$. Gli autori dichiarano una qualità
paragonabile a quella dei mille passi «entro i venti e i cento passi», ma la
loro stessa tabella, letta con attenzione, suggerisce qualche cautela in più.
La parità vera arriva a cento passi e non a cinquanta, dove la qualità è già
un po’ inferiore; a venti la misura di qualità peggiora di più della metà, e
sotto i venti crolla. Il risultato dipende anche dai dati: sul dataset di
volti usato dagli autori, nemmeno cento passi bastano a raggiungere la qualità
dei mille. È un compromesso regolabile fra costo e fedeltà.

La mappa deterministica rumore→immagine rende inoltre significative le
interpolazioni in $\mathbf{x}_T$ e permette la ricostruzione (quasi) esatta di
un'immagine a partire dal suo rumore. Il legame con la prospettiva delle SDE,
vista a proposito dello score, è preciso: il campionatore
DDIM con $\eta = 0$ è una discretizzazione dell'ODE del flusso di probabilità
associata alla SDE di {cite}`song2021score`.

`````

## Chi indovina il rumore? La U-Net, una vecchia conoscenza

Finora la rete è stata trattata come una scatola con due ingressi, l'immagine
rovinata e il numero del passo, e un'uscita della stessa forma dell'immagine:
la mappa del rumore stimato, pixel per pixel, alla stessa risoluzione. Serve
dunque un'architettura in cui entri un'immagine ed esca un'immagine, e la
{doc}`sezione su detection e segmentazione
</VisioneArtificiale/detection-segmentazione>` ha già presentato lo strumento
adatto: la U-Net di Ronneberger, Fischer e Brox {cite}`ronneberger2015u`, nata
nel 2015 per segmentare immagini biomediche.

`````{tab} Elementare

Nel capitolo sulla visione artificiale la U-Net imparava a dire, pixel per
pixel, «questo è cellula, questo è sfondo». Qui le si chiede la stessa
operazione, ma la risposta diventa «ecco quanto rumore c'è su questo pixel».
Il suo metodo consiste nel guardare la foto due volte: prima si allontana, e
da lontano il pulviscolo sparisce e restano le forme grandi; poi si
riavvicina, per scrivere la risposta punto per punto.

Da lontano, però, i dettagli minuti andrebbero perduti, e il disturbo è
fatto di dettagli minuti. Per questo la rete mantiene dei ponti
diretti fra la fase in cui si allontana e quella in cui si riavvicina, che
trasportano i dettagli intatti. A mezza distanza, e di nuovo nel punto più
lontano, la rete si ferma anche a confrontare ogni zona della foto con tutte
le altre. Da più vicino non lo fa, perché le zone sarebbero troppe e il
confronto richiederebbe troppo lavoro. (Attenzione:
l'allontanarsi e il riavvicinarsi avvengono *dentro la rete*, in una sola
interrogazione, e non hanno niente a che vedere con l'andata e il ritorno
della diffusione, che sono i mille passi.)

Resta da dire alla rete a che punto della scala sta lavorando. Il numero del
passo entra come un'etichetta attaccata alla foto («questo è il livello 700 su
1000»), e la rete la rilegge a ogni stadio del lavoro, da lontano come da
vicino. In questo modo [una sola rete serve tutti i livelli di
rovina]{.pt-matita}: quando il rumore è forte sgrossa le forme, quando è debole
rifinisce i dettagli.

`````

`````{tab} Superiore

La stessa rete che nella segmentazione assegnava a ogni pixel la sua classe
qui gli attribuisce la sua quota di rumore. Si compone di un encoder che
comprime, di un decoder che riespande e delle *skip connections*, che
trasportano i dettagli fini dalla discesa alla risalita; queste ultime sono
preziose, perché il rumore è per sua natura un dettaglio ad alta frequenza.

Resta da fornire alla rete il tempo. Il passo $t$ vi entra come
**embedding sinusoidale**, la stessa tecnica degli encoding di posizione dei
Transformer {cite}`vaswani2017attention` con $t$ al posto della posizione
nella frase; l'embedding viene trasformato da un piccolo MLP e sommato alle
feature di *ogni* blocco della U-Net. Così [una sola rete serve tutti i mille
livelli di rumore]{.pt-matita}: $t$ le indica in quale punto della scala sta
lavorando, cioè se deve delineare forme globali (rumore alto) o rifinire
texture (rumore basso). La U-Net di DDPM aggiunge infine blocchi di
self-attention alla risoluzione $16 \times 16$ (nei modelli $32 \times 32$),
dove i pixel sono già abbastanza pochi perché confrontarli tutti fra loro
costi poco, e uno nel blocco centrale, alla risoluzione più bassa. L'articolo
nomina solo i primi; il secondo si trova nel codice di riferimento.

`````

Questa combinazione, una rete di visione a cui si aggiunge il numero del
passo, è una soluzione provvisoria: il {doc}`Diffusion Transformer
</ModelliDiffusione/diffusion-transformer>` sostituirà l'intera U-Net con un
Transformer, che invece di comprimere l'immagine e poi riespanderla la
divide in tessere e le tratta come le parole di una frase. Lo stesso passaggio
era già avvenuto nella visione artificiale, con i Vision Transformer
{cite}`dosovitskiy2021image`.

## La diffusione in miniatura: una spirale di punti

Tutto il meccanismo si scrive in poche decine di righe di PyTorch, purché si
scelgano dati abbastanza piccoli da poterli osservare direttamente. Useremo
punti del piano disposti a spirale: ogni «dato» non è una fotografia da un
milione di numeri, ma una coppia di coordinate, cioè due numeri soltanto.
L'andata li disperderà in una nuvola informe, e la rete imparerà a ridisporli
a spirale. Il procedimento è lo stesso delle immagini; cambia soltanto la
dimensione dei dati.

Il programma si divide in quattro parti, che corrispondono nell'ordine ai
quattro pezzi del meccanismo: i dati con la forma chiusa dell'andata, la rete
$\boldsymbol{\epsilon}_\theta$, il ciclo che minimizza
$\mathcal{L}_{\text{semplice}}$ e il campionamento ancestrale.

Cominciamo dai dati e dall'andata:

```python
import numpy as np
import torch
from torch import nn

torch.manual_seed(0)
rng = np.random.default_rng(0)

# --- Dati: 2000 punti disposti a spirale, coordinate in [-1, 1] ---
n = 2000
angolo = 3.0 * np.pi * np.sqrt(rng.uniform(size=n))    # angolo lungo la spirale
raggio = angolo / (3.0 * np.pi)                        # il raggio cresce con l'angolo
spirale = np.stack([raggio * np.cos(angolo),
                    raggio * np.sin(angolo)], axis=1)  # shape (2000, 2)
spirale += 0.02 * rng.standard_normal(spirale.shape)   # leggero spessore del tratto
x0 = torch.tensor(spirale, dtype=torch.float32)        # (2000, 2)

# --- Schedule del rumore: lo stesso di DDPM ---
T = 1000
beta = torch.linspace(1e-4, 0.02, T)       # beta_t, shape (T,)
alpha = 1.0 - beta                         # alpha_t
alpha_bar = torch.cumprod(alpha, dim=0)    # alpha_t barrato, shape (T,)

def rumorizza(x0, t, eps):
    """Forma chiusa dell'andata: x_t dato x_0, per t interi in [0, T-1]."""
    ab = alpha_bar[t].unsqueeze(1)                     # (B, 1)
    return ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps    # (B, 2)
```

La successione dei mille coefficienti (le variabili `beta`, `alpha` e
`alpha_bar`) è lo schedule del rumore, la tabella dei livelli dell'andata,
fissata una volta per tutte prima di cominciare.

L'esempio trascura un dettaglio, su cui tornerà la {doc}`sezione su Stable
Diffusion </ModelliDiffusione/stable-diffusion>`. Lo schedule di DDPM
presuppone dati con varianza vicina a 1 per componente, perché è sotto questa
condizione che $\mathrm{Var}(\mathbf{x}_t) = 1$ a ogni passo. I punti della
spirale hanno invece una deviazione standard di circa mezza unità per
coordinata, cioè una varianza attorno a un quarto. Il segnale è quindi più
debole del previsto a ogni livello, e il rumore lo copre già a livelli più
bassi di quelli per cui lo schedule è calibrato. Qui il difetto non fa danno,
perché la spirale riemerge lo stesso; in Stable Diffusion sì, e il
rimedio, una moltiplicazione che riporta i dati alla scala giusta, diventa una
costante scritta dentro il modello.

Poi la rete. Qui la U-Net non serve, perché i dati non sono immagini: basta la
rete più semplice, alcuni strati di neuroni in sequenza, che si indica con la
sigla MLP. Il numero del passo, che dice a quale livello di rumore si trova il
punto, viene aggiunto in coda alle due coordinate. Una rete, però, interpreta
male un numero da 0 a 999 scritto così com'è, e per questo lo si riscrive come
una fila di numeri fra $-1$ e $1$, ricavati da seni e coseni: è
l’**embedding sinusoidale**, la stessa tecnica degli encoding di posizione dei
Transformer:

```python
def embedding_tempo(t, dim=16):
    """Embedding sinusoidale del passo t: da (B,) a (B, dim)."""
    freq = torch.exp(torch.arange(dim // 2) * (-np.log(10000.0) / (dim // 2)))
    ang = t.float().unsqueeze(1) * freq.unsqueeze(0)   # (B, dim/2)
    return torch.cat([ang.sin(), ang.cos()], dim=1)    # (B, dim)

class PredittoreRumore(nn.Module):
    """La rete epsilon_theta(x_t, t): un MLP al posto della U-Net."""
    def __init__(self, dim_t=16, dim_h=128):
        super().__init__()
        self.dim_t = dim_t
        self.rete = nn.Sequential(
            nn.Linear(2 + dim_t, dim_h), nn.SiLU(),
            nn.Linear(dim_h, dim_h), nn.SiLU(),
            nn.Linear(dim_h, 2),                       # stima del rumore 2D
        )

    def forward(self, x, t):
        emb = embedding_tempo(t, self.dim_t)           # (B, dim_t)
        return self.rete(torch.cat([x, emb], dim=1))   # (B, 2)
```

Il ciclo di addestramento minimizza $\mathcal{L}_{\text{semplice}}$ su gruppi
di 256 punti, detti *minibatch*: per ciascun punto estrae un livello $t$
uniforme e un rumore $\boldsymbol{\epsilon}$, costruisce $\mathbf{x}_t$ con
`rumorizza` e confronta il rumore vero con quello stimato. Di ogni punto del
minibatch si conosce la risposta, perché è il ciclo stesso a generare il
rumore. L'errore quadratico medio che ne risulta si chiama `loss`, il nome
inglese con cui lo si trova ovunque, e il ciclo lo fa diminuire:

```python
modello = PredittoreRumore()
ottimizzatore = torch.optim.Adam(modello.parameters(), lr=2e-3)

for passo in range(30000):
    idx = torch.randint(0, n, (256,))         # minibatch di 256 punti
    batch = x0[idx]                           # (256, 2)
    t = torch.randint(0, T, (256,))           # un livello di rumore per esempio
    eps = torch.randn_like(batch)             # il rumore "vero" (la soluzione)
    x_t = rumorizza(batch, t, eps)            # (256, 2)
    predetto = modello(x_t, t)                # (256, 2), rumore stimato
    loss = ((eps - predetto) ** 2).mean()     # MSE: la loss semplice di DDPM
    ottimizzatore.zero_grad()
    loss.backward()
    ottimizzatore.step()
    if passo % 5000 == 0:
        print(f"passo {passo:5d}  loss {loss.item():.3f}")
```

Infine la discesa lungo la catena, con le tre mosse del passo: correzione,
riscalatura e rimescolamento. In letteratura questa procedura si chiama
**campionamento ancestrale**, perché ogni gradino si estrae a partire da
quello che lo precede, come in un albero genealogico, dove per arrivare
all'ultimo discendente bisogna passare da tutti gli antenati. Qui il percorso
va dal rumore in ingresso alla spirale in uscita, attraverso mille valutazioni
della rete. Le tre mosse sono indicate nei commenti; la terza si riconosce
anche a colpo d'occhio, perché è l'unica che chiama di nuovo il generatore di
numeri casuali:

```python
@torch.no_grad()
def campiona(n_campioni=1000):
    """Percorre la catena inversa da x_T (rumore puro) a x_0."""
    x = torch.randn(n_campioni, 2)                        # x_T ~ N(0, I)
    for t in reversed(range(T)):
        t_batch = torch.full((n_campioni,), t)            # (B,), tutti uguali a t
        eps_pred = modello(x, t_batch)                    # rumore stimato
        coeff = beta[t] / (1.0 - alpha_bar[t]).sqrt()     # quanto se ne toglie
        # mossa 1 (correzione) e mossa 2 (riscalatura): mu_theta(x_t, t)
        media = (x - coeff * eps_pred) / alpha[t].sqrt()
        if t > 0:
            # mossa 3 (rimescolamento): sigma_t * z, sigma_t = sqrt(beta_t).
            # E' il termine piu' grande dei tre, non un ritocco
            x = media + beta[t].sqrt() * torch.randn_like(x)
        else:
            x = media                    # ultimo passo: niente rumore fresco
    return x                             # (n_campioni, 2)

nuovi = campiona()
print(nuovi.shape)   # torch.Size([1000, 2]): mille coppie di coordinate

# "nuovi" e' una parola grossa: verifichiamola senza disegnare niente. Si
# confronta quanto dista un punto generato dal piu' vicino dell'archivio con
# quanto distano fra loro due punti dell'archivio: se i due numeri si
# somigliano, i generati cadono *fra* quelli di partenza, cioe' sulla spirale
# ma in posti dove non c'era nessuno
da_archivio = torch.cdist(nuovi, x0).min(dim=1).values
fra_archivio = torch.cdist(x0, x0).fill_diagonal_(float("inf")).min(dim=1).values
print(f"generato -> archivio: {da_archivio.median():.3f}   "
      f"archivio -> archivio: {fra_archivio.median():.3f}")
# generato -> archivio: 0.009   archivio -> archivio: 0.006
```

Disegnando `nuovi` con un grafico a dispersione si vede la spirale riemergere
dalla nuvola informe, e i due numeri stampati dicono la stessa cosa senza
bisogno di disegnare. Sono due mediane: la mediana è il valore che sta a metà
della fila quando si ordinano tutte le distanze dalla più piccola alla più
grande, con metà dei valori sotto e metà sopra.

Un punto generato dista $0{,}009$ dal punto d'archivio più vicino, mentre due
punti d'archivio vicini distano fra loro $0{,}006$; le distanze sono misurate
sul piano della spirale, che è largo circa due unità. I due numeri non sono
uguali, e non devono esserlo: conta che siano dello stesso ordine, perché è
questo a distinguere «i generati cadono in mezzo agli originali» da «i
generati sono copie». Nel secondo caso il primo numero sarebbe stato vicino a
zero, e non una volta e mezza il secondo. I punti generati sono quindi
*nuovi*, e non copie dei duemila di partenza.

Prima di chiudere l'esempio servono due avvertenze pratiche. La prima riguarda
le trentamila iterazioni del ciclo: sono quelle dell'addestramento, e non hanno
niente a che vedere con i mille livelli di rumore (a ogni iterazione se ne
estrae uno a caso per ciascun punto). Trentamila iterazioni da 256 punti fanno
quasi otto milioni di esempi, e servono tutti: con poche migliaia di iterazioni
la forma esce appena abbozzata. La seconda riguarda il tempo: l'intero esempio
richiede meno di un minuto su un portatile.

Restano due esperimenti istruttivi. Il primo è interrompere il campionamento a
metà strada, per osservare la forma «mezza decisa». Il secondo è passare da
questi punti alle immagini: l'unica modifica
sostanziale è sostituire l'MLP con una U-Net e le coppie di coordinate con
griglie di pixel, mentre schedule, loss e cicli restano gli stessi, salvo le
forme dei tensori (in `rumorizza` il coefficiente va allargato a
`(B, 1, 1, 1)` invece che a `(B, 1)`, e `campiona` estrae griglie
`(n, 3, H, W)` invece di coppie).

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L’andata non si impara: è una procedura fissa. A ogni passo il valore di
  ogni pixel si attenua un poco e riceve un pizzico di disturbo casuale, come
  nella tazza sempre piena in cui a ogni giro un cucchiaino di caffè lascia il
  posto a uno di latte. Dopo mille giri resta solo pulviscolo, e una
  scorciatoia permette di arrivare a un livello di rovina qualsiasi senza
  ripercorrere i passi uno per uno.
- La rete impara a indicare il disturbo, e non l'immagine pulita: non il
  pizzico dell'ultimo passo, ma tutto il disturbo accumulato a partire dalla
  foto pulita. Chiedere il disturbo invece della foto cambia anche quanto
  contano nel voto i diversi livelli di rovina: rispetto al voto sulla foto,
  pesano di più i passi poco rovinati. La risposta esatta la conosciamo sempre,
  perché il disturbo lo abbiamo fabbricato noi: è il mazzo di carte con le
  soluzioni sul retro.
- Generare vuol dire partire da un pulviscolo mai visto e ripetere mille volte
  tre mosse: cancellare la scheggia di disturbo che la rete indica, alzare il
  volume di tutto ciò che resta, gettare sopra una manciata di rumore nuovo
  (tranne all'ultimo passo, dove la terza mossa si salta). Si toglie solo una
  scheggia perché, togliendo tutto il disturbo in un colpo, si otterrebbe una
  macchia sfocata, la media di tutte le immagini possibili sotto quel
  pulviscolo.
- Per i primi novecento passi su mille la manciata è dalle sette alle dieci
  volte più grande della scheggia (al passo 500: 0,1002 contro 0,0105);
  nell'ultimo decimo si riduce fino a pareggiarla, e sull'ultimo gradino
  sparisce del tutto. Il passo non «solleva un velo»: rimescola molto più di
  quanto pulisca. L'immagine emerge lo stesso per due ragioni, che vanno tenute
  insieme: la cancellatura è mirata (finché la rete indovina, cioè quasi fino
  in fondo), mentre il rumore nuovo è sempre estratto a caso; e il volume,
  salendo a ogni passo, ingrandisce di centocinquanta volte tutto ciò che le
  cancellature hanno depositato. Alla fine il disegno è cresciuto di
  centocinquanta volte e il disturbo è calato di cento: un guadagno di
  quindicimila volte.
- Sotto il cofano il voto discende da un principio, che chiede al modello di
  ritenere probabili le fotografie vere; DDPM però lo riequilibra a mano: il
  principio darebbe agli sbagli sul disturbo un peso molto maggiore nei livelli
  meno rovinati, mentre DDPM li conta allo stesso modo in tutti i livelli, e
  così il modello genera immagini migliori ma giudica peggio quelle vere.
  Indicando il disturbo, la rete impara anche il verso della salita: su una
  mappa sterminata in cui ogni punto è un'immagine possibile e l'altezza è la
  sua credibilità, è la direzione in cui spostarsi, in ogni punto, per
  guadagnare quota. Le due scuole che per anni hanno lavorato in parallelo
  («insegniamo a togliere il rumore» e «insegniamo il verso della salita»)
  costruivano lo stesso oggetto.
- DDIM cambia la procedura, non il modello. La scala di mille gradini non è
  l'unica che attraversa quei livelli di rovina: esiste un'intera famiglia di
  scale, tutte percorribili con la stessa rete già addestrata, e una di esse
  non ha scossoni. Meno scossoni ha la procedura, meglio sopporta i salti, e
  quella senza scossoni si può percorrere con qualche decina di fermate invece
  di mille. La varietà resta allora affidata interamente al pulviscolo di
  partenza, che diventa un codice dell'immagine: dallo stesso pulviscolo esce
  sempre la stessa figura, e passando gradualmente da un codice all'altro
  un'immagine sfuma nell'altra.
- La rete che indovina il disturbo è la U-Net già vista nella segmentazione:
  guarda la foto sempre più da lontano e poi si riavvicina, con dei ponti fra
  le due fasi. Il numero del passo entra come un'etichetta attaccata alla foto,
  che la rete rilegge a ogni stadio del lavoro. In seguito un Transformer
  prenderà il suo posto, come racconta il {doc}`Diffusion Transformer
  </ModelliDiffusione/diffusion-transformer>`.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L’andata è fissa: $q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) =
  \mathcal{N}(\sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\ \beta_t \mathbf{I})$ con
  schedule $\beta_t$; la forma chiusa $\mathbf{x}_t =
  \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}$
  salta da $\mathbf{x}_0$ a qualunque passo, e $\mathbf{x}_T$ è rumore
  gaussiano puro.
- La rete $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ impara a predire il
  rumore, non l'immagine: il bersaglio ha la stessa scala per ogni $t$, e la
  loss è l'errore quadratico medio
  $\mathbb{E}\lVert\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\rVert^2$
  {cite}`ho2020denoising`, cioè una regressione, stabile come un problema
  supervisionato.
- Generare significa partire da
  $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ e risalire la catena
  in $T$ passi; ogni passo sottrae una frazione del rumore stimato, riscala per
  $1/\sqrt{\alpha_t}$ e inietta rumore fresco di deviazione standard
  $\sigma_t$ (tranne all'ultimo).
- Il rapporto fra iniezione e sottrazione è
  $\sqrt{\alpha_t(1-\bar{\alpha}_t)}/\sqrt{\beta_t}$, cioè fra 7 e 10 per i
  primi novecento passi (scende a 1 solo negli ultimi cento): si inietta molto
  più di quanto si sottragga. Il livello di rumore cala comunque, ma pochissimo
  per passo (quattro decimillesimi a $t = 500$), perché la sottrazione è
  allineata al rumore, mentre l'iniezione si somma in varianza. Il rapporto fra
  le ampiezze di segnale e rumore cresce di circa $15\,700$ volte, cioè $157$
  (la riscalatura) per $100$ (la riduzione del rumore): in ordini di grandezza,
  circa metà del guadagno viene dalla riscalatura, non dalla sottrazione. La
  letteratura definisce quel rapporto sui quadrati delle ampiezze, e in quel
  caso anche i numeri vanno elevati al quadrato.
- Sotto il cofano: la loss è una versione ripesata di $-\mathrm{ELBO}$, il
  bound variazionale da minimizzare, in cui i passi ad alto rumore sono
  favoriti di un fattore ~50 a scapito della verosimiglianza; predire il
  rumore equivale a stimare lo score $\nabla_{\mathbf{x}_t} \log
  q(\mathbf{x}_t)$, e DDPM e i modelli score-based discretizzano due SDE della
  stessa famiglia (VP e VE) {cite}`song2021score`.
- DDIM {cite}`song2021denoising` usa lo stesso modello con un campionamento
  deterministico ($\eta = 0$) su qualche decina di passi: su CIFAR-10 la
  qualità dei mille passi si raggiunge verso i cento, sui volti di CelebA
  nemmeno lì, e a venti è già degradata. È possibile perché la loss dipende
  solo dalle marginali $q(\mathbf{x}_t \mid \mathbf{x}_0)$, non dalla catena
  markoviana. Con $\eta = 1$ si ritrova il campionatore ancestrale nella
  variante $\sigma_t^2 = \tilde{\beta}_t$, non in quella
  $\sigma_t^2 = \beta_t$ usata qui.
- $\boldsymbol{\epsilon}_\theta$ è una U-Net {cite}`ronneberger2015u` (la
  stessa della segmentazione) con il passo $t$ iniettato come embedding
  sinusoidale; nella sezione su DiT verrà sostituita da un Transformer.
```

`````

La diffusione descritta finora è una scala di mille gradini, che la rete
impara a scendere. Il numero mille, però, è una scelta, non un dato di natura:
se i gradini diventano infiniti e bassissimi, la scala diventa una rampa. In
formule, l'andata diventa un'equazione differenziale stocastica e il ritorno la
sua inversa, e di quest'inversa esiste anche una versione deterministica che
attraversa le stesse nuvole di punti negli stessi istanti. È il tema della
{doc}`sezione sul limite continuo </ModelliDiffusione/sde-e-ode>`, che spiega
perché il campionamento ancestrale e DDIM, pur sembrando due procedure
diverse, percorrono due equazioni con le stesse distribuzioni a ogni istante.

